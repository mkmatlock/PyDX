import base64
import io
import zipfile

import pandas as pd
import pytest

from pydx import PyDX


@pytest.fixture
def peak_db(tmp_path):
    db = PyDX(tmp_path / 'peaks.sqlite')

    def store(name, columns, rows):
        pd.DataFrame(rows, columns=columns.split()).to_sql(name, db.engine, index=False)

    def zip_xml(xml):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, 'w') as archive:
            archive.writestr('model.xml', xml)
        return buffer.getvalue()

    model = zip_xml('''<PeakModel><ApexRT>5</ApexRT><LeftRT>4</LeftRT>
        <RightRT>6</RightRT><Width>0.5</Width>
        <IntensityRange><double>0</double><double>100</double></IntensityRange>
        </PeakModel>''')
    blob = zip_xml(f'<Model><Data>{base64.b64encode(model).decode()}</Data></Model>')
    store('ConsolidatedUnknownCompoundItems', 'ID', [(1,), (2,)])
    store('ConsolidatedUnknownCompoundItemsUnknownCompoundInstanceItems',
          'ConsolidatedUnknownCompoundItemsID UnknownCompoundInstanceItemsWorkflowID UnknownCompoundInstanceItemsID',
          [(1, 10, 1), (2, 20, 1)])
    store('UnknownCompoundInstanceItems', 'WorkflowID ID', [(10, 1), (20, 1)])
    store('UnknownCompoundInstanceItemsUnknownCompoundIonInstanceItems',
          'UnknownCompoundInstanceItemsWorkflowID UnknownCompoundInstanceItemsID UnknownCompoundIonInstanceItemsWorkflowID UnknownCompoundIonInstanceItemsID',
          [(10, 1, 10, 2), (20, 1, 20, 2)])
    store('UnknownCompoundIonInstanceItemsChromatogramPeakItems',
          'UnknownCompoundIonInstanceItemsWorkflowID UnknownCompoundIonInstanceItemsID ChromatogramPeakItemsWorkflowID ChromatogramPeakItemsID',
          [(10, 2, 10, 3), (10, 2, 10, 4), (20, 2, 20, 3)])
    store('ConsolidatedUnknownCompoundItemsBestHitIonInstanceItems',
          'ConsolidatedUnknownCompoundItemsID BestHitIonInstanceItemsWorkflowID BestHitIonInstanceItemsID',
          [(1, 10, 2), (2, 20, 2)])
    store('BestHitIonInstanceItems', 'WorkflowID ID', [(10, 2), (20, 2)])
    store('BestHitIonInstanceItemsMassSpectrumItems',
          'BestHitIonInstanceItemsWorkflowID BestHitIonInstanceItemsID MassSpectrumItemsWorkflowID MassSpectrumItemsID',
          [(10, 2, 10, 5), (10, 2, 10, 6), (20, 2, 20, 5)])
    store('MassSpectrumItems', 'WorkflowID ID', [(10, 5), (10, 6), (20, 5)])
    store('ChromatogramPeakItemsMassSpectrumItems',
          'ChromatogramPeakItemsWorkflowID ChromatogramPeakItemsID MassSpectrumItemsWorkflowID MassSpectrumItemsID',
          [(10, 3, 10, 5), (10, 3, 10, 6), (10, 4, 10, 6), (20, 3, 20, 5)])
    store('ChromatogramPeakItems',
          'WorkflowID ID FileID Area Mass ApexRT ApexIntensity LeftRT RightRT FWHM IsotopeNumber PQFFWHM2B PQFJ PQFM PQFZZI IsRefPeak PeakModel',
          [(10, 3, 7, 100, 200, 5, 100, 4, 6, 0.5, 0, 1, 2, 3, 4, 1, blob),
           (10, 4, 7, 50, 201, 5, 50, 4, 6, 0.5, 1, 5, 6, 7, 8, 0, None),
           (20, 3, 8, 300, 400, 5, 300, 4, 6, 0.5, 0, 9, 10, 11, 12, 1, blob)])
    yield db
    db.engine.dispose()


@pytest.fixture(params=['get_compound_peaks', '_get_compound_peaks_old'])
def fetch_peaks(peak_db, request):
    return getattr(peak_db, request.param)


def test_compound_peaks_preserve_isotopes_and_decode_models(fetch_peaks):
    peaks = fetch_peaks([1])
    assert peaks.index.names == ['FeatureID', 'FileID']
    assert peaks.index.tolist() == [(1, 7), (1, 7)]
    assert peaks.columns.tolist() == [
        'Area', 'Mass', 'ApexRT', 'ApexIntensity', 'LeftRT', 'RightRT', 'FWHM',
        'IsotopeNumber', 'PQFFWHM2B', 'PQFJ', 'PQFM', 'PQFZZI', 'IsRefPeak', 'PeakModel',
    ]
    peaks = peaks.sort_values('IsotopeNumber')
    assert peaks.Area.tolist() == [100, 50]
    assert peaks.IsRefPeak.tolist() == [1, 0]
    assert peaks[['PQFFWHM2B', 'PQFJ', 'PQFM', 'PQFZZI']].values.tolist() == [
        [1, 2, 3, 4], [5, 6, 7, 8],
    ]
    pd.testing.assert_series_equal(
        peaks.PeakModel.iloc[0],
        pd.Series([5., 4., 6., 0.5, 0., 100.],
                  index=['apexRT', 'leftRT', 'rightRT', 'width', 'intensityLow', 'intensityHigh']),
    )
    assert peaks.PeakModel.iloc[1] is None


def test_compound_peaks_all_and_multiple_features(fetch_peaks):
    all_peaks = fetch_peaks()
    assert sorted(all_peaks.index.tolist()) == [(1, 7), (1, 7), (2, 8)]
    assert all_peaks.loc[(2, 8), 'Area'].iloc[0] == 300
    selected = fetch_peaks([1, 2, 1])
    pd.testing.assert_frame_equal(all_peaks, selected)


@pytest.mark.parametrize('feature_ids', [[], [999], ['1) OR 1=1 --']])
def test_compound_peaks_empty_selection(fetch_peaks, feature_ids):
    peaks = fetch_peaks(feature_ids)
    assert peaks.empty
    assert peaks.index.names == ['FeatureID', 'FileID']
    assert 'PeakModel' in peaks.columns


def test_compound_peaks_require_spectrum_links(peak_db):
    with peak_db.engine.begin() as connection:
        connection.exec_driver_sql(
            'DELETE FROM ChromatogramPeakItemsMassSpectrumItems '
            'WHERE ChromatogramPeakItemsID = 4'
        )
    assert peak_db.get_compound_peaks([1]).Area.tolist() == [100]
    assert sorted(peak_db._get_compound_peaks_old([1]).Area.tolist()) == [50, 100]
