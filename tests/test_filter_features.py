from types import SimpleNamespace

import pandas as pd
import pytest
from click.testing import CliRunner

from scripts import filter_features


@pytest.mark.parametrize('args, expected', [
    ([], [12, 23, 34, 45]),
    (['--area', '10'], [12, 23, 34]),
    (['--quality', '5'], [12, 23, 45]),
    (['--area', '10', '--quality', '5'], [23]),
    (['--area', '10', '-N', '2'], [23, 34]),
    (['--quality', '5', '-N', '2'], [23, 45]),
    (['--area', '10', '--quality', '5', '-N', '2'], [23]),
    (['--area', '10', '--quality', '5', '-N', '3'], []),
])
def test_filter_features(tmp_path, monkeypatch, args, expected):
    alignment = tmp_path / 'alignment.cdResult'
    alignment.touch()
    ids = [12, 23, 34, 45]
    features = pd.DataFrame({
        'ID': ids,
        'Area': [[10, 9], [10, 11], [12, 10], [9, 9]],
        'PeakRating': [[5, 6], [6, 7], [5, 5], [6, 6]],
    })
    db = SimpleNamespace(
        feature_ids=ids,
        iterate_features=lambda ids: iter([features.iloc[:2], features.iloc[2:]]),
    )
    monkeypatch.setattr(filter_features, 'PyDX', lambda path: db)
    result = CliRunner().invoke(filter_features.main, [str(alignment), *args])
    assert result.exit_code == 0, (result.output, result.exception)
    assert '4/4' in result.stderr
    assert result.stdout == ''.join(f'{feature_id}\n' for feature_id in expected)
