import pandas as pd
import pytest
from click.testing import CliRunner

from scripts import export_peak_data
from tests.test_peak_integrals import integration_db


@pytest.mark.parametrize('selection, expected', [
    (None, [1, 2, 3, 4]),
    ('2\n\n1\n2\n', [2, 1]),
    ('', []),
])
def test_export_peak_data(integration_db, tmp_path, monkeypatch, selection, expected):
    db, paths = integration_db
    monkeypatch.setattr(export_peak_data, 'PyDX', lambda path: db)
    directory = tmp_path / 'xml'
    directory.mkdir()
    paths[7].rename(directory / 'signal.mzML')

    args = [str(db.path), '--batch-size', '1']
    if selection is not None:
        ids = tmp_path / 'ids.txt'
        ids.write_text(selection)
        args.extend(['--feature-ids', str(ids)])

    result = CliRunner().invoke(export_peak_data.main, args)
    assert result.exit_code == 0, (result.output, result.exception)
    data = pd.read_csv(tmp_path / 'integration.peaks.csv')
    assert data.FeatureID.tolist() == expected
    assert data.columns.tolist() == [
        'FeatureID', 'SampleIdentifier', 'area', 'ppm', 'polarity', 'mass',
        'retention_time', 'left', 'right', 'source', 'mean', 'variance', 'count',
        'adj_mean', 'adj_var', 'adj_count', 'PQFFWHM2B', 'PQFJ', 'PQFM', 'PQFZZI', 'quality',
    ]
    assert data.ppm.eq(5).all()
    assert data.SampleIdentifier.eq('signal').all()
    if expected:
        assert data.area.iloc[0] == pytest.approx(1200.)


@pytest.mark.parametrize('directory_name', ['xml', 'custom'])
def test_export_extra_blanks(integration_db, tmp_path, monkeypatch, directory_name):
    db, paths = integration_db
    monkeypatch.setattr(export_peak_data, 'PyDX', lambda path: db)
    directory = tmp_path / directory_name
    directory.mkdir()
    paths[7] = paths[7].rename(directory / 'signal.mzML')
    args = [str(db.path), '--batch-size', '1']
    if directory_name != 'xml':
        args.extend(['--mzml-dir', str(directory)])
    for name in ['blank1', 'blank2']:
        blank = directory / f'{name}.mzML'
        blank.write_bytes(paths[7].read_bytes())
    blank_list = tmp_path / 'blanks.txt'
    entries = f'blank1.mzML\n\n{blank.name}\n'
    blank_list.write_text(entries, encoding='utf-8-sig')
    args.extend(['--extra-blanks', str(blank_list), '--ppm', '100'])
    order = tmp_path / 'order.txt'
    order.write_text('blank2\n\nother\nsignal\n', encoding='utf-8-sig')
    args.extend(['--run-order', str(order)])

    runner = CliRunner()
    result = runner.invoke(export_peak_data.main, args)
    assert result.exit_code == 0, (result.output, result.exception)
    data = pd.read_csv(tmp_path / 'integration.peaks.csv')
    assert data.FeatureID.tolist() == [1] * 3 + [2] * 3 + [3] * 3 + [4] * 3
    assert data.columns[:4].tolist() == ['FeatureID', 'SampleIdentifier', 'run_order', 'area']
    assert data.run_order.fillna(-1).tolist() == [3, -1, 0] * 4
    assert 'FileID' not in data.columns
    assert data.SampleIdentifier.tolist() == ['signal', 'blank1', 'blank2'] * 4
    assert data.source.iloc[:3].tolist() == ['detected', 'imputed', 'imputed']
    assert data.ppm.eq(100).all()
    assert data.area.iloc[0] == pytest.approx(240e6)
    assert data.retention_time.iloc[:3].tolist() == [1., 2., 2.]
    assert data.left.iloc[:3].tolist() == [.5, 1., 1.]

    for path in [blank, blank_list, order]:
        result = runner.invoke(export_peak_data.main, args + ['-o', str(path)])
        assert result.exit_code == 1
        assert 'Output must be separate' in result.output

    for path in [paths[7], blank]:
        blank_list.write_text(entries + path.name)
        result = runner.invoke(export_peak_data.main, args)
        assert result.exit_code == 1
        assert 'Duplicate sample' in result.output

    blank_list.write_text(entries + 'missing.mzML')
    result = runner.invoke(export_peak_data.main, args)
    assert result.exit_code == 1
    assert 'blanks.txt:4: missing blank file' in result.output

    blank_list.write_text('../blanks.txt')
    result = runner.invoke(export_peak_data.main, args)
    assert result.exit_code == 1
    assert 'blank file must be inside' in result.output


def test_duplicate_run_order(tmp_path):
    alignment = tmp_path / 'alignment.cdResult'
    alignment.touch()
    order = tmp_path / 'order.txt'
    order.write_text('signal\nsignal\n')
    result = CliRunner().invoke(export_peak_data.main, [str(alignment), '--run-order', str(order)])
    assert result.exit_code == 1
    assert 'order.txt:2: duplicate sample identifier signal' in result.output
