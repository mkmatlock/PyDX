import pandas as pd
import pytest

from pydx import PyDX


@pytest.fixture
def missing_peak_db(tmp_path):
    db = PyDX(tmp_path / 'missing.sqlite')
    pd.DataFrame({'ID': [1, 2]}).to_sql(
        'ConsolidatedUnknownCompoundItems', db.engine, index=False,
    )
    pd.DataFrame(
        [(1, 10, 3), (1, 10, 4), (2, 20, 3)],
        columns=['ConsolidatedUnknownCompoundItemsID',
                 'MissingCompoundIonInstanceItemsWorkflowID',
                 'MissingCompoundIonInstanceItemsID'],
    ).to_sql('ConsolidatedUnknownCompoundItemsMissingCompoundIonInstanceItems',
             db.engine, index=False)
    pd.DataFrame(
        [(10, 3, 1, '[M+H]+1', 1, 289.2, 10., 9., 11., 0.3, 100., 8, 7, 'F7', 0, None),
         (10, 4, 2, '[M+Na]+1', 1, 311.2, 10., 9.5, 11.5, None, 20., 32, 7, 'F7', 0, None),
         (20, 3, 1, '[M+H]+1', 1, 289.2, 12., 11., 13., 0.4, 200., 16, 8, 'F8', 0, None)],
        columns=['WorkflowID', 'ID', 'AbstractIonID', 'IonDescription', 'Charge',
                 'Mass', 'RetentionTime', 'LeftRetentionTime', 'RightRetentionTime',
                 'FWHM', 'Area', 'FillStatus', 'FileID', 'StudyFileID', 'Checked', 'Tags'],
    ).to_sql('MissingCompoundIonInstanceItems', db.engine, index=False)
    yield db
    db.engine.dispose()


def test_missing_peaks_preserve_ions_and_rename_times(missing_peak_db):
    peaks = missing_peak_db.get_missing_peaks([1]).sort_values('ID')
    assert peaks.index.names == ['FeatureID', 'FileID']
    assert peaks.index.tolist() == [(1, 7), (1, 7)]
    assert peaks.columns.tolist() == [
        'WorkflowID', 'ID', 'AbstractIonID', 'IonDescription', 'Charge', 'Mass',
        'ApexRT', 'LeftRT', 'RightRT', 'FWHM', 'Area', 'FillStatus',
        'StudyFileID', 'Checked', 'Tags',
    ]
    assert peaks.Area.tolist() == [100., 20.]
    assert peaks.FillStatus.tolist() == [8, 32]
    assert peaks[['ApexRT', 'LeftRT', 'RightRT']].values.tolist() == [
        [10., 9., 11.], [10., 9.5, 11.5],
    ]
    assert pd.isna(peaks.FWHM.iloc[1])


def test_missing_peaks_all_and_multiple_features(missing_peak_db):
    peaks = missing_peak_db.get_missing_peaks()
    assert sorted(peaks.index.tolist()) == [(1, 7), (1, 7), (2, 8)]
    assert peaks.loc[(2, 8), 'Area'].iloc[0] == 200.
    pd.testing.assert_frame_equal(peaks, missing_peak_db.get_missing_peaks([1, 2, 1]))


@pytest.mark.parametrize('feature_ids', [[], [999], ['1) OR 1=1 --']])
def test_missing_peaks_empty_selection(missing_peak_db, feature_ids):
    peaks = missing_peak_db.get_missing_peaks(feature_ids)
    assert peaks.empty
    assert peaks.index.names == ['FeatureID', 'FileID']
    assert {'Area', 'Mass', 'ApexRT', 'LeftRT', 'RightRT', 'FillStatus'} <= set(peaks.columns)
