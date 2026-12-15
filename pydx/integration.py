"""Integration of measured centroid XICs on the aligned retention-time axis."""

import re

import numpy as np
from scipy.integrate import trapezoid


_QUALITY_COLUMNS = ('PQFFWHM2B', 'PQFJ', 'PQFM', 'PQFZZI', 'PeakQuality')
_NO_QUALITY = (np.nan,) * len(_QUALITY_COLUMNS)


def _reference_polarity(ion):
    match = re.search(r'([+-])\d*$', ion.strip())
    if match is None:
        raise ValueError(f'Cannot determine polarity from reference ion {ion!r}')
    return 1 if match[1] == '+' else 2


def _load_ms1(path, correction):
    import pyopenms as oms

    experiment = oms.MSExperiment()
    oms.MzMLFile().load(str(path), experiment)
    spectra = {1: [], 2: []}
    if correction is not None:
        original = np.asarray(correction.OriginalRT, dtype=float)
        corrected = np.asarray(correction.CorrectedRT, dtype=float)
        if (len(original) < 2 or original.shape != corrected.shape
                or not np.isfinite(original).all() or not np.isfinite(corrected).all()
                or not (np.diff(original) > 0).all()
                or not (np.diff(corrected) > 0).all()):
            raise ValueError('RT correction must contain finite, strictly increasing time vectors')
    for spectrum in experiment:
        polarity = int(spectrum.getInstrumentSettings().getPolarity())
        if spectrum.getMSLevel() != 1 or polarity not in spectra:
            continue
        rt = spectrum.getRT() / 60
        if not spectrum.isSorted():
            spectrum.sortByPosition()
        mz, intensity = spectrum.get_peaks()
        spectra[polarity].append((rt, mz, intensity))
    aligned = {}
    for polarity, scans in spectra.items():
        scans.sort(key=lambda scan: scan[0])
        times = np.array([scan[0] for scan in scans])
        if not (np.diff(times) > 0).all():
            raise ValueError(f'MS1 retention times must be distinct for polarity {polarity}')
        spectra[polarity] = (times, scans)
        if correction is not None:
            # Keep early scans outside the correction curve for adjacent statistics.
            lo = times.searchsorted(original[0])
            hi = times.searchsorted(original[-1], side='right')
            aligned[polarity] = (np.interp(times[lo:hi], original, corrected), scans[lo:hi])
    return spectra, aligned if correction is not None else spectra


def _xic(scans, mass, ppm):
    xic = []
    tolerance = mass * ppm * 1e-6
    for _, mz, intensity in scans:
        lo = np.searchsorted(mz, mass - tolerance, side='left')
        hi = np.searchsorted(mz, mass + tolerance, side='right')
        xic.append(float(intensity[lo:hi].max()) if hi > lo else 0.)
    return np.asarray(xic)


def _scan_statistics(measured):
    mean = float(measured.mean()) if measured.size else np.nan
    variance = float(measured.var()) if measured.size else np.nan
    return mean, variance, int(measured.size)


def _adjacent_statistics(times, scans, mass, left, right, ppm=5.):
    """Measure the preceding peak-width window on the sample time axis."""
    if not np.isfinite([left, right]).all() or left <= 0 or right <= left:
        return np.nan, np.nan, 0
    start = times.searchsorted(max(0., left - (right - left)))
    stop = times.searchsorted(left, side='right')
    return _scan_statistics(_xic(scans[start:stop], mass, ppm))


def _fwhm_to_base(y, times, apex):
    """Interpolate the first rise to half height and first fall after the apex."""
    half = y[apex] / 2

    def crossing(i, j):
        fraction = (half - y[i]) / (y[j] - y[i])
        return times[i] + fraction * (times[j] - times[i])

    # Bridge internal missing centroids for width only. At either end use
    # the nearest zero scan, or the boundary if still above half height.
    left, right = times[0], times[-1]
    if y[0] < half:
        i = np.argmax(y >= half)
        before = np.flatnonzero(y[:i])
        left = crossing(before[-1] if before.size else i - 1, i)
    if y[-1] < half:
        # Ignore isolated trailing signals surrounded by missing scans.
        keep = y[apex:] > 0
        keep[1:-1] &= keep[:-2] | keep[2:]
        indices = apex + np.flatnonzero(keep)
        below = np.flatnonzero(y[indices] < half)
        if below.size:
            i = below[0]
            right = crossing(indices[i - 1], indices[i])
        else:
            right = crossing(indices[-1], indices[-1] + 1)
    return (right - left) / (times[-1] - times[0])


def _flank_depth(y, envelope):
    """Deepest dip from the running maximum, moving from one edge inward."""
    # CD skips the first point following each new maximum.
    return np.max(envelope[:-2] - y[2:], where=envelope[:-2] == envelope[1:-1], initial=0.)


def _get_peak_quality(intensities, times=None):
    """Return FWHM/base, jaggedness, modality, zig-zag index and quality (0–100).

    Approximate Compound Discoverer 3.3 peak shape factors using the supplied
    window as the peak base. Assume equally spaced scans if times are omitted.
    Lower factors are better. Each costs up to 25 points in the PyDX score.
    """
    y = np.asarray(intensities, dtype=float)
    if y.size < 3 or not np.isfinite(y).all():
        return _NO_QUALITY
    apex = y.argmax()
    height = y[apex]
    baseline = (y[0] + y[1] + y[-2] + y[-1]) / 4
    if height <= 0 or height <= baseline:
        return _NO_QUALITY

    if times is None:
        times = np.arange(y.size)
    fwhm = _fwhm_to_base(y, times, apex)

    # CD omits the last slope and allows one reversal for the apex.
    slopes = np.diff(y[:-1])
    slopes[np.abs(slopes) < .05 * height] = 0
    changes = np.count_nonzero(slopes[1:] * slopes[:-1] < 0)
    jaggedness = max(0, changes - 1) / (y.size - 2)

    left = np.maximum.accumulate(y)
    right = np.maximum.accumulate(y[::-1])[::-1]
    # Modality excludes the apex and its immediate neighbors on both sides.
    stop = max(0, apex - 1)
    start = apex + 2
    modality = max(
        _flank_depth(y[:stop], left[:stop]),
        _flank_depth(y[start:][::-1], right[start:][::-1]),
    ) / height
    valleys = np.minimum(left, right) - y
    zigzag = valleys[1:-1].mean() / (height - baseline)

    factors = fwhm, jaggedness, modality, zigzag
    quality = 100 - 25 * sum(min(factor, 1.) for factor in factors)
    return (*factors, quality)


def _integrate_xic(times, scans, mass, left, right, ppm=5.):
    """Return area, scan mean, population variance, count and XIC quality.

    Statistics include measured scans within the inclusive window, including
    zero-signal scans, but exclude interpolated boundary intensities. With no
    scans in the window, mean and variance are NaN. Quality uses the same
    bounded trace as the area, including interpolated endpoints.
    """
    if (not np.isfinite([mass, left, right]).all() or mass <= 0 or left >= right):
        raise ValueError('Peak mass and RT bounds must be finite, with mass > 0 and LeftRT < RightRT')
    if len(times) < 2 or left < times[0] or right > times[-1]:
        return np.nan, np.nan, np.nan, 0, *_NO_QUALITY
    start = max(0, np.searchsorted(times, left, side='right') - 1)
    stop = min(len(times), np.searchsorted(times, right, side='left') + 1)
    rt = times[start:stop]
    xic = _xic(scans[start:stop], mass, ppm)
    measured = xic[(rt >= left) & (rt <= right)]
    inside = (rt > left) & (rt < right)
    t = np.r_[left, rt[inside], right]
    y = np.interp(t, rt, xic)
    return float(trapezoid(y, t * 60)), *_scan_statistics(measured), *_get_peak_quality(y, t)


def _base_bounds(refs):
    """Use the largest detected reference peak with a usable window."""
    if refs.empty:
        return np.nan, np.nan
    peaks = refs[['Area', 'LeftRT', 'RightRT']].astype(float)
    peaks = peaks[np.isfinite(peaks).all(axis=1) & (peaks.LeftRT < peaks.RightRT)]
    if peaks.empty:
        return np.nan, np.nan
    peak = peaks.loc[peaks.Area.idxmax()]
    return peak.LeftRT, peak.RightRT
