"""Filter Compound Discoverer features by peak area and quality."""

import sys
from pathlib import Path

import click
import pandas as pd
from tqdm import tqdm

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pydx import PyDX


@click.command()
@click.argument('alignment', type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option('--area', type=float, help='Require peak area at least this large.')
@click.option('--quality', type=float, help='Require peak rating strictly above this value.')
@click.option('-N', 'min_samples', type=click.IntRange(min=1), default=1, show_default=True,
              help='Minimum number of samples meeting all specified thresholds.')
def main(alignment, area, quality, min_samples):
    """Print matching feature IDs from ALIGNMENT, one per line. By default, print all IDs."""
    db = PyDX(alignment)
    ids = db.feature_ids
    with tqdm(total=len(ids), desc='Filtering features', unit='feature', file=sys.stderr) as progress:
        if area is None and quality is None:
            for feature_id in ids:
                click.echo(feature_id)
                progress.update(1)
            return

        for batch in db.iterate_features(ids):
            matches = None
            if area is not None:
                matches = pd.DataFrame(batch.Area.tolist()) >= area
            if quality is not None:
                good_quality = pd.DataFrame(batch.PeakRating.tolist()) > quality
                matches = good_quality if matches is None else matches & good_quality

            keep = matches.sum(axis=1) >= min_samples
            for feature_id in batch.ID[keep.to_numpy()]:
                click.echo(feature_id)
            progress.update(len(batch))


if __name__ == '__main__':
    main()
