"""Integration of measured centroid XICs on the aligned retention-time axis."""

import re

import numpy as np
from scipy.integrate import trapezoid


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


def _xic(scans, mass):
    xic = []
    tolerance = mass * 5e-6
    for _, mz, intensity in scans:
        lo = np.searchsorted(mz, mass - tolerance, side='left')
        hi = np.searchsorted(mz, mass + tolerance, side='right')
        xic.append(float(intensity[lo:hi].max()) if hi > lo else 0.)
    return np.asarray(xic)


def _scan_statistics(measured):
    mean = float(measured.mean()) if measured.size else np.nan
    variance = float(measured.var()) if measured.size else np.nan
    return mean, variance, int(measured.size)


def _adjacent_statistics(times, scans, mass, left, right):
    """Measure the preceding peak-width window on the sample time axis."""
    if not np.isfinite([left, right]).all() or left <= 0 or right <= left:
        return np.nan, np.nan, 0
    start = times.searchsorted(max(0., left - (right - left)))
    stop = times.searchsorted(left, side='right')
    return _scan_statistics(_xic(scans[start:stop], mass))


def _integrate_xic(times, scans, mass, left, right):
    """Return area, scan mean, population variance and count for a 5 ppm XIC.

    Statistics include measured scans within the inclusive window, including
    zero-signal scans, but exclude interpolated boundary intensities. With no
    scans in the window, mean and variance are NaN.
    """
    if (not np.isfinite([mass, left, right]).all() or mass <= 0 or left >= right):
        raise ValueError('Peak mass and RT bounds must be finite, with mass > 0 and LeftRT < RightRT')
    if len(times) < 2 or left < times[0] or right > times[-1]:
        return np.nan, np.nan, np.nan, 0
    start = max(0, np.searchsorted(times, left, side='right') - 1)
    stop = min(len(times), np.searchsorted(times, right, side='left') + 1)
    rt = times[start:stop]
    xic = _xic(scans[start:stop], mass)
    measured = xic[(rt >= left) & (rt <= right)]
    inside = (rt > left) & (rt < right)
    t = np.r_[left, rt[inside], right]
    y = np.interp(t, rt, xic)
    return float(trapezoid(y, t * 60)), *_scan_statistics(measured)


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
