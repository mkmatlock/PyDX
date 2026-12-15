import numpy as np
import pandas as pd
import pyopenms as oms
import pytest

from pydx import PyDX
from pydx.integration import _integrate_xic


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
    yield db, {7: path}
    db.engine.dispose()


def test_integrals_use_measured_signal_and_aligned_time(integration_db):
    db, file_map = integration_db
    result = db.get_peak_integrals([1, 2, 3, 4], file_map)
    assert result.index.names == ['FeatureID', 'FileID']
    # Positive trace: 60 * (7.5 + 10 + 2.5); negative trace: 5 * 4 * 60.
    # The missing positive centroid at corrected RT 4 stays zero.
    assert result.loc[(1, 7), 'Area'] == pytest.approx(1200.)
    # Only actual scans at corrected RT 2 and 4 contribute to statistics.
    assert result.loc[(1, 7), 'Mean'] == pytest.approx(5.)
    assert result.loc[(1, 7), 'Variance'] == pytest.approx(25.)
    assert result.loc[(2, 7), 'Area'] == pytest.approx(1200.)
    assert result.loc[(2, 7), 'Mean'] == pytest.approx(5.)
    assert result.loc[(2, 7), 'Variance'] == 0.
    assert result.loc[(3, 7), 'Area'] == 0.
    assert result.loc[(3, 7), 'Mean'] == 0.
    assert result.loc[(3, 7), 'Variance'] == 0.
    assert result.N.tolist() == [2, 2, 2, 0]
    assert pd.api.types.is_integer_dtype(result.N)
    assert pd.isna(result.loc[(4, 7), 'Area'])
    assert result.loc[(4, 7), ['Mean', 'Variance']].isna().all()
    assert result.loc[(1, 7), 'BoundsSource'] == 'detected'
    assert result.loc[(2, 7), 'BoundsSource'] == 'missing'
    assert result.loc[(2, 7), 'Polarity'] == 2
    assert result.loc[(1, 7), 'LeftRT'] == .5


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
    assert db.get_peak_integrals([], file_map).empty
    assert 'N' in db.get_peak_integrals([], file_map).columns
    assert db.get_peak_integrals([1], {}).empty
    with pytest.raises(ValueError, match='Unknown feature IDs'):
        db.get_peak_integrals([999], file_map)


def test_integrals_do_not_extrapolate_beyond_scan_coverage(integration_db):
    db, file_map = integration_db
    # Without alignment, raw scans cover only 0..3 min, not the 1..5 min window.
    db._corrected_retention_times_data = db._corrected_retention_times_data.iloc[:0]
    assert db.get_peak_integrals([1], file_map).loc[(1, 7), ['Area', 'Mean', 'Variance']].isna().all()
    assert db.get_peak_integrals([1], file_map).loc[(1, 7), 'N'] == 0


def test_integral_interpolates_boundaries_between_two_scans():
    times = np.array([0., 2.])
    scans = [(0., np.array([100.]), np.array([0.])),
             (2., np.array([100.]), np.array([20.]))]
    area, mean, variance, n = _integrate_xic(times, scans, 100., .5, 1.5)
    assert area == pytest.approx(600.)
    assert np.isnan(mean) and np.isnan(variance)
    assert n == 0
    # Actual scans at the window boundaries are included exactly once.
    assert _integrate_xic(times, scans, 100., 0., 2.) == pytest.approx((1200., 10., 100., 2))


def test_integral_statistics_with_one_measured_scan():
    times = np.array([0., 1., 2.])
    scans = [(rt, np.array([100.]), np.array([signal]))
             for rt, signal in zip(times, [0., 10., 0.])]
    _, mean, variance, n = _integrate_xic(times, scans, 100., .5, 1.5)
    assert mean == 10.
    assert variance == 0.
    assert n == 1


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
    assert result.loc[(1, 7), ['LeftRT', 'RightRT']].tolist() == [.5, 2.5]
    assert result.loc[(2, 7), ['LeftRT', 'RightRT']].tolist() == [.5, 2.5]
    blanks = result.xs('blank', level='FileID')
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
    assert result.loc[(1, 7), ['LeftRT', 'RightRT']].tolist() == [.5, 2.5]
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
    result = db.get_peak_integrals([1, 2], dict.fromkeys([7, 8, 9], file_map[7]))
    for fid in (1, 2):
        bounds = result.loc[fid, ['LeftRT', 'RightRT']]
        np.testing.assert_allclose(bounds.to_numpy(), [[.5, 2.5], [1., 2.6], [1., 5.]])


def test_adjacent_statistics_use_sample_width_after_correction(integration_db):
    db, file_map = integration_db
    # Aligned bounds [1, 5] map to [2, 3]. The adjacent window is [1, 2],
    # including the scan before the correction curve begins.
    db._corrected_retention_times_data.at[0, 'OriginalRT'] = np.array([2., 3.])
    db._corrected_retention_times_data.at[0, 'CorrectedRT'] = np.array([1., 5.])
    result = db.get_peak_integrals([1, 2, 4], file_map)
    columns = ['Adjacent Mean', 'Adjacent Variance', 'Adjacent N']
    assert result.loc[(1, 7), columns].tolist() == [5., 25., 2]
    assert result.loc[(2, 7), columns].tolist() == [5., 0., 2]
    assert result.loc[(4, 7), columns[:2]].isna().all()
    assert result.loc[(4, 7), 'Adjacent N'] == 0
    assert pd.api.types.is_integer_dtype(result['Adjacent N'])


def test_adjacent_statistics_clip_at_zero_and_include_blanks(integration_db):
    db, file_map = integration_db
    result = db.get_peak_integrals([1], file_map, extra_blanks={'blank': file_map[7]})
    columns = ['Adjacent Mean', 'Adjacent Variance', 'Adjacent N']
    # Sample [0, 0.5] contains only the zero-signal scan at 0.
    assert result.loc[(1, 7), columns].tolist() == [0., 0., 1]
    # Blank [0, 1] includes both endpoints even though the peak exceeds coverage.
    assert result.loc[(1, 'blank'), columns].tolist() == [5., 25., 2]
