import numpy as np
import pandas as pd
import pyopenms as oms
import pytest

from pydx import PyDX
from pydx.integration import _get_peak_quality, _integrate_xic


QUALITY_COLUMNS = ['PQFFWHM2B', 'PQFJ', 'PQFM', 'PQFZZI', 'PeakQuality']


def test_peak_quality_matches_compound_discoverer_trace():
    # CD 3.3.2 example, ChromatogramPeakItems ID 327. Intensities scaled to apex.
    times = [0.99106026, 1.01631129, 1.04164672, 1.06710958, 1.09256005,
             1.11834943, 1.17025471, 1.19569647, 1.22135293, 1.24645841]
    y = np.array([0, 0, .44700925, 1, .52762268, 0, 0, .19874247, 0, 0])
    factors = [.19508145, .125, .19874247, .04968562]
    for scale in (1, 1e6):
        *actual, score = _get_peak_quality(y * scale, times)
        assert actual == pytest.approx(factors, abs=1e-6)
        assert score == pytest.approx(100 - 25 * sum(factors))


def test_peak_quality_interpolates_width_and_penalizes_split_peaks():
    smooth = _get_peak_quality([0, 1, 3, 1, 0])
    assert smooth == pytest.approx((.375, 0, 0, 0, 90.625))
    # Half height at scans 3.5 and 7. The valley depths sum to 4 + 3 + 5.
    split = _get_peak_quality([0, 4, 0, 1, 9, 10, 0, 5, 3, 0])
    assert split[:4] == pytest.approx((3.5 / 9, 4 / 8, .3, 12 / (8 * 8.25)))
    assert 0 <= split[-1] < smooth[-1]


def test_peak_quality_caps_zigzag_penalty_only():
    assert _get_peak_quality([9, 9, 0, 0, 10, 9, 9]) == pytest.approx((1, 0, .9, 3.6, 27.5))


@pytest.mark.parametrize('y', [[], [1], [0, 1], [0, 0, 0], [5, 5, 5], [0, np.nan, 0]])
def test_peak_quality_unavailable(y):
    assert np.isnan(_get_peak_quality(y)).all()


@pytest.fixture
def integration_db(tmp_path, monkeypatch):
    db = PyDX(tmp_path / 'integration.sqlite')
    pd.DataFrame({
        'ID': [1, 2, 3, 4], 'MassOverCharge': [100., 200., 300., 400.],
        'ReferenceIon': ['[M+H]+1', '[M-H]-1', '[M+H]+1', '[M+H]+1'],
        'RetentionTime': [2., 2., 2., 2.],
    }).to_sql('ConsolidatedUnknownCompoundItems', db.engine, index=False)
    index = pd.MultiIndex.from_tuples([(1, 7)], names=['FeatureID', 'FileID'])
    detected = pd.DataFrame({
        'Mass': [100.], 'ApexRT': [2.], 'LeftRT': [1.], 'RightRT': [5.],
        'IsRefPeak': [1], 'Area': [999999.],
    }, index=index)
    missing = pd.DataFrame({
        'FeatureID': [1, 2, 3], 'FileID': [7, 7, 7],
        'Mass': [100., 200., 300.], 'ApexRT': [2., 2., 2.],
        'LeftRT': [4., 1., 1.], 'RightRT': [6., 5., 5.],
        'IonDescription': ['[M+H]+1', '[M-H]-1', '[M+H]+1'],
        'Charge': [1, -1, 1], 'FillStatus': [8, 32, 16], 'Area': [999999.] * 3,
    }).set_index(['FeatureID', 'FileID'])
    monkeypatch.setattr(db, 'get_compound_peaks', lambda ids: detected)
    monkeypatch.setattr(db, 'get_missing_peaks', lambda ids: missing)
    db._corrected_retention_times_data = pd.DataFrame({
        'FileID': [7], 'OriginalRT': [np.array([0., 3.])],
        'CorrectedRT': [np.array([0., 6.])],
    })
    experiment = oms.MSExperiment()
    for minute, intensity in enumerate([0., 10., 0., 10.]):
        for level, polarity, mass, signal in [
            (1, oms.IonSource.Polarity.POSITIVE, 100., intensity),
            (1, oms.IonSource.Polarity.NEGATIVE, 200., 5.),
            (2, oms.IonSource.Polarity.POSITIVE, 100., 1e6),
        ]:
            spectrum = oms.MSSpectrum()
            spectrum.setRT(minute * 60.)
            spectrum.setMSLevel(level)
            settings = spectrum.getInstrumentSettings()
            settings.setPolarity(polarity)
            spectrum.setInstrumentSettings(settings)
            # A neighboring centroid outside 5 ppm must never contribute.
            masses = [mass, mass + .01] if signal else [mass + .01]
            signals = [signal, 1e6] if signal else [1e6]
            spectrum.set_peaks((np.array(masses), np.array(signals)))
            experiment.addSpectrum(spectrum)
    path = tmp_path / 'signal.mzML'
    oms.MzMLFile().store(str(path), experiment)
    db._samples_data = pd.DataFrame({'StudyFileID': [42], 'SampleIdentifier': ['signal']})
    db._workflow_data = pd.DataFrame({'FileID': [7], 'StudyFileID': [42]})
    yield db, {7: path}
    db.engine.dispose()


def test_integrals_use_measured_signal_and_aligned_time(integration_db):
    db, file_map = integration_db
    result = db.get_peak_integrals([1, 2, 3, 4], file_map)
    assert result.index.names == ['FeatureID', 'SampleIdentifier']
    # Positive trace: 60 * (7.5 + 10 + 2.5); negative trace: 5 * 4 * 60.
    # The missing positive centroid at corrected RT 4 stays zero.
    assert result.loc[(1, 'signal'), 'Area'] == pytest.approx(1200.)
    # Only actual scans at corrected RT 2 and 4 contribute to statistics.
    assert result.loc[(1, 'signal'), 'Mean'] == pytest.approx(5.)
    assert result.loc[(1, 'signal'), 'Variance'] == pytest.approx(25.)
    assert result.loc[(2, 'signal'), 'Area'] == pytest.approx(1200.)
    assert result.loc[(2, 'signal'), 'Mean'] == pytest.approx(5.)
    assert result.loc[(2, 'signal'), 'Variance'] == 0.
    assert result.loc[(3, 'signal'), 'Area'] == 0.
    assert result.loc[(3, 'signal'), 'Mean'] == 0.
    assert result.loc[(3, 'signal'), 'Variance'] == 0.
    assert result.N.tolist() == [2, 2, 2, 0]
    assert pd.api.types.is_integer_dtype(result.N)
    assert pd.isna(result.loc[(4, 'signal'), 'Area'])
    assert result.loc[(4, 'signal'), ['Mean', 'Variance']].isna().all()
    assert result.loc[(1, 'signal'), 'BoundsSource'] == 'detected'
    assert result.loc[(2, 'signal'), 'BoundsSource'] == 'missing'
    assert result.loc[(2, 'signal'), 'Polarity'] == 2
    assert result.loc[(1, 'signal'), 'LeftRT'] == .5
    # The integrated window includes interpolated endpoints: [5, 10, 0, 5].
    assert result.loc[(1, 'signal'), QUALITY_COLUMNS].tolist() == pytest.approx((1, 0, 0, .5, 62.5))
    assert result.loc[2:, QUALITY_COLUMNS].isna().all().all()
    assert all(pd.api.types.is_float_dtype(result[col]) for col in QUALITY_COLUMNS)


def test_integrals_custom_ppm(integration_db):
    db, file_map = integration_db
    # Move the detected peak 10 ppm from the feature mass.
    db.get_compound_peaks([1]).loc[(1, 7), 'Mass'] = 100.001
    assert db.get_peak_integrals([1], file_map).iloc[0].BoundsSource == 'missing'
    peak = db.get_peak_integrals([1], file_map, ppm=15).iloc[0]
    assert peak.BoundsSource == 'detected'
    assert peak.Area == pytest.approx(1200.)
    # At 100 ppm the stronger neighboring centroid enters both windows.
    wide = db.get_peak_integrals([1], file_map, ppm=100).iloc[0]
    assert wide.Mean == wide['Adjacent Mean'] == 1e6
    assert wide.Area == pytest.approx(240e6)


@pytest.mark.parametrize('ppm', [0, -1, np.inf, np.nan])
def test_integrals_reject_invalid_ppm(integration_db, ppm):
    db, file_map = integration_db
    with pytest.raises(ValueError, match='ppm'):
        db.get_peak_integrals([1], file_map, ppm=ppm)


def test_integrals_load_each_file_once(integration_db, monkeypatch):
    import pydx.integration as integration

    db, file_map = integration_db
    calls = []
    load = integration._load_ms1

    def counted_load(path, correction):
        calls.append(path)
        return load(path, correction)

    monkeypatch.setattr(integration, '_load_ms1', counted_load)
    db.get_peak_integrals(None, file_map)
    assert calls == list(file_map.values())


def test_integrals_empty_and_unknown_features(integration_db):
    db, file_map = integration_db
    empty = db.get_peak_integrals([], file_map)
    assert empty.empty
    assert {'N', *QUALITY_COLUMNS} <= set(empty.columns)
    assert db.get_peak_integrals([1], {}).empty
    with pytest.raises(ValueError, match='Unknown feature IDs'):
        db.get_peak_integrals([999], file_map)


def test_integrals_do_not_extrapolate_beyond_scan_coverage(integration_db):
    db, file_map = integration_db
    # Without alignment, raw scans cover only 0..3 min, not the 1..5 min window.
    db._corrected_retention_times_data = db._corrected_retention_times_data.iloc[:0]
    assert db.get_peak_integrals([1], file_map).loc[(1, 'signal'), ['Area', 'Mean', 'Variance']].isna().all()
    assert db.get_peak_integrals([1], file_map).loc[(1, 'signal'), 'N'] == 0


def test_integral_interpolates_boundaries_between_two_scans():
    times = np.array([0., 2.])
    scans = [(0., np.array([100.]), np.array([0.])),
             (2., np.array([100.]), np.array([20.]))]
    area, mean, variance, n, *quality = _integrate_xic(times, scans, 100., .5, 1.5)
    assert area == pytest.approx(600.)
    assert np.isnan(mean) and np.isnan(variance)
    assert n == 0
    assert np.isnan(quality).all()
    # Actual scans at the window boundaries are included exactly once.
    assert _integrate_xic(times, scans, 100., 0., 2.)[:4] == pytest.approx((1200., 10., 100., 2))


def test_integral_statistics_with_one_measured_scan():
    times = np.array([0., 1., 2.])
    scans = [(rt, np.array([100.]), np.array([signal]))
             for rt, signal in zip(times, [0., 10., 0.])]
    _, mean, variance, n, *quality = _integrate_xic(times, scans, 100., .5, 1.5)
    assert mean == 10.
    assert variance == 0.
    assert n == 1
    assert quality == pytest.approx((1, 0, 0, 0, 75))


def test_integrals_validate_rt_corrections(integration_db):
    db, file_map = integration_db
    db._corrected_retention_times_data.at[0, 'CorrectedRT'] = np.array([6., 0.])
    with pytest.raises(ValueError, match='strictly increasing'):
        db.get_peak_integrals([1], file_map)


def test_extra_blanks_use_feature_bounds_and_raw_scans(integration_db):
    db, file_map = integration_db
    with db.engine.begin() as conn:
        conn.exec_driver_sql('ALTER TABLE ConsolidatedUnknownCompoundItems ADD COLUMN LeftRT REAL')
        conn.exec_driver_sql('ALTER TABLE ConsolidatedUnknownCompoundItems ADD COLUMN RightRT REAL')
        conn.exec_driver_sql('UPDATE ConsolidatedUnknownCompoundItems SET LeftRT=1, RightRT=2')
    result = db.get_peak_integrals([1, 2, 4], file_map, extra_blanks={'blank': file_map[7]})
    assert result.loc[(1, 'signal'), ['LeftRT', 'RightRT']].tolist() == [.5, 2.5]
    assert result.loc[(2, 'signal'), ['LeftRT', 'RightRT']].tolist() == [.5, 2.5]
    blanks = result.xs('blank', level='SampleIdentifier')
    assert blanks.BoundsSource.eq('imputed').all()
    assert blanks.LeftRT.eq(1.).all() and blanks.RightRT.eq(2.).all()
    assert blanks.Mass.tolist() == [100., 200., 400.]
    assert blanks.Polarity.tolist() == [1, 2, 1]
    assert blanks.Area.tolist() == pytest.approx([300., 300., 0.])
    assert blanks.Mean.tolist() == [5., 5., 0.]
    assert blanks.Variance.tolist() == [25., 0., 0.]
    assert blanks.N.tolist() == [2, 2, 2]


def test_blank_only_without_consolidated_bounds(integration_db):
    db, file_map = integration_db
    result = db.get_peak_integrals([1, 2, 4], {}, extra_blanks={'blank': file_map[7]})
    assert result.BoundsSource.eq('imputed').all()
    assert result.loc[(1, 'blank'), ['LeftRT', 'RightRT']].tolist() == [1., 5.]
    assert result.loc[(2, 'blank'), ['LeftRT', 'RightRT']].isna().all()
    assert result.loc[(4, 'blank'), ['LeftRT', 'RightRT', 'Area']].isna().all()
    assert result.N.eq(0).all()


def test_blank_uses_largest_detected_reference_peak(integration_db, monkeypatch):
    db, file_map = integration_db
    peaks = db.get_compound_peaks([1]).reset_index()
    detected = pd.concat([
        peaks,
        peaks.assign(FileID=8, ApexRT=2., Area=1e6),
        peaks.assign(FileID=8, ApexRT=1.5, LeftRT=1., RightRT=2., Area=2e6),
        peaks.assign(IsRefPeak=0, Area=3e6),
    ]).set_index(['FeatureID', 'FileID'])
    monkeypatch.setattr(db, 'get_compound_peaks', lambda ids: detected)
    result = db.get_peak_integrals([1], file_map, extra_blanks={'blank': file_map[7]})
    assert result.loc[(1, 'signal'), ['LeftRT', 'RightRT']].tolist() == [.5, 2.5]
    blank = result.loc[(1, 'blank')]
    assert (blank.LeftRT, blank.RightRT, blank.Area, blank.N) == (1., 2., 300., 2)


def test_identical_aligned_bounds_map_to_each_sample(integration_db, monkeypatch):
    db, file_map = integration_db
    detected = db.get_compound_peaks([1]).reset_index()
    missing = db.get_missing_peaks([2]).reset_index()

    def duplicate_files(rows):
        return pd.concat([rows.assign(FileID=f) for f in (7, 8, 9)]).set_index(['FeatureID', 'FileID'])

    monkeypatch.setattr(db, 'get_compound_peaks', lambda ids: duplicate_files(detected))
    monkeypatch.setattr(db, 'get_missing_peaks', lambda ids: duplicate_files(missing))
    db._corrected_retention_times_data.loc[1] = [8, np.array([0., 1., 3.]), np.array([0., 1., 6.])]
    db._samples_data = pd.DataFrame({'StudyFileID': [44, 42, 43],
                                     'SampleIdentifier': ['third', 'signal', 'second']})
    db._workflow_data = pd.DataFrame({'FileID': [9, 8, 7], 'StudyFileID': [44, 43, 42]})
    result = db.get_peak_integrals([1, 2], dict.fromkeys([7, 8, 9], file_map[7]))
    for fid in (1, 2):
        bounds = result.loc[fid, ['LeftRT', 'RightRT']]
        assert bounds.index.tolist() == ['signal', 'second', 'third']
        np.testing.assert_allclose(bounds.to_numpy(), [[.5, 2.5], [1., 2.6], [1., 5.]])


def test_adjacent_statistics_use_sample_width_after_correction(integration_db):
    db, file_map = integration_db
    # Aligned bounds [1, 5] map to [2, 3]. The adjacent window is [1, 2],
    # including the scan before the correction curve begins.
    db._corrected_retention_times_data.at[0, 'OriginalRT'] = np.array([2., 3.])
    db._corrected_retention_times_data.at[0, 'CorrectedRT'] = np.array([1., 5.])
    result = db.get_peak_integrals([1, 2, 4], file_map)
    columns = ['Adjacent Mean', 'Adjacent Variance', 'Adjacent N']
    assert result.loc[(1, 'signal'), columns].tolist() == [5., 25., 2]
    assert result.loc[(2, 'signal'), columns].tolist() == [5., 0., 2]
    assert result.loc[(4, 'signal'), columns[:2]].isna().all()
    assert result.loc[(4, 'signal'), 'Adjacent N'] == 0
    assert pd.api.types.is_integer_dtype(result['Adjacent N'])


def test_adjacent_statistics_clip_at_zero_and_include_blanks(integration_db):
    db, file_map = integration_db
    result = db.get_peak_integrals([1], file_map, extra_blanks={'blank': file_map[7]})
    columns = ['Adjacent Mean', 'Adjacent Variance', 'Adjacent N']
    # Sample [0, 0.5] contains only the zero-signal scan at 0.
    assert result.loc[(1, 'signal'), columns].tolist() == [0., 0., 1]
    # Blank [0, 1] includes both endpoints even though the peak exceeds coverage.
    assert result.loc[(1, 'blank'), columns].tolist() == [5., 25., 2]


def test_integrals_require_distinct_known_sample_names(integration_db):
    db, file_map = integration_db
    with pytest.raises(ValueError, match='Missing sample identifiers'):
        db.get_peak_integrals([1], {99: file_map[7]})
    with pytest.raises(ValueError, match='distinct'):
        db.get_peak_integrals([1], file_map, extra_blanks={'signal': file_map[7]})
