"""Export integrated peaks from a Compound Discoverer alignment and its mzML files."""

import math
import sys
from pathlib import Path

import click

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pydx import PyDX


EXPORT_COLUMNS = {
    'Area': 'area', 'ppm': 'ppm', 'Polarity': 'polarity', 'Mass': 'mass',
    'ApexRT': 'retention_time', 'LeftRT': 'left', 'RightRT': 'right',
    'BoundsSource': 'source', 'Mean': 'mean', 'Variance': 'variance', 'N': 'count',
    'Adjacent Mean': 'adj_mean', 'Adjacent Variance': 'adj_var', 'Adjacent N': 'adj_count',
    'PQFFWHM2B': 'PQFFWHM2B', 'PQFJ': 'PQFJ', 'PQFM': 'PQFM', 'PQFZZI': 'PQFZZI',
    'PeakQuality': 'quality',
}


def read_feature_ids(path):
    ids = {}
    with path.open(encoding='utf-8-sig') as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    ids[int(line)] = None
                except ValueError:
                    raise click.ClickException(f'{path}:{number}: expected an integer feature ID')
    return list(ids)


def read_run_order(path):
    order = {}
    with path.open(encoding='utf-8-sig') as stream:
        for position, line in enumerate(stream):
            name = line.strip()
            if not name:
                continue
            if name in order:
                raise click.ClickException(f'{path}:{position + 1}: duplicate sample identifier {name}')
            order[name] = position
    return order


def read_blank_paths(path, directory):
    blanks = []
    with path.open(encoding='utf-8-sig') as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            blank = directory / line.strip()
            if not blank.resolve().is_relative_to(directory.resolve()):
                raise click.ClickException(f'{path}:{number}: blank file must be inside {directory}')
            if not blank.is_file():
                raise click.ClickException(f'{path}:{number}: missing blank file {blank}')
            blanks.append(blank)
    return blanks


def sample_files(db, directory):
    try:
        names = db.sample_names_by_file_id()
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    paths = {fid: directory / f'{name}.mzML' for fid, name in names.items()}
    for path in paths.values():
        if not path.is_file():
            raise click.ClickException(f'Missing {path}. Use --mzml-dir to specify the mzML directory.')
    return paths, set(names.values())


@click.command()
@click.argument('alignment', type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option('-o', '--output', type=click.Path(dir_okay=False, path_type=Path),
              help='CSV destination. Defaults to <alignment stem>.peaks.csv beside the alignment.')
@click.option('--feature-ids', type=click.Path(exists=True, dir_okay=False, path_type=Path),
              help='Text file with one feature ID per line. Defaults to all features.')
@click.option('--mzml-dir', type=click.Path(exists=True, file_okay=False, path_type=Path),
              help='Directory containing <SampleIdentifier>.mzML files. Defaults to xml beside the alignment.')
@click.option('--extra-blanks', 'blank_list',
              type=click.Path(exists=True, dir_okay=False, path_type=Path),
              help='Text file listing one blank mzML file per line, relative to --mzml-dir.')
@click.option('--run-order', type=click.Path(exists=True, dir_okay=False, path_type=Path),
              help='One sample identifier per line. Export the zero-based line number as run_order. '
                   'Unlisted samples have an empty run_order.')
@click.option('--ppm', type=float, default=5., show_default=True,
              help='Mass tolerance in parts per million for peak selection and integration.')
@click.option('--batch-size', type=click.IntRange(min=1), default=1000, show_default=True,
              help='Features per batch. Larger batches reduce mzML rereads but use more memory.')
def main(alignment, output, feature_ids, mzml_dir, blank_list, run_order, ppm, batch_size):
    """Integrate peaks for each feature and sample in ALIGNMENT."""
    if not math.isfinite(ppm) or ppm <= 0:
        raise click.BadParameter('must be finite and positive', param_hint='--ppm')
    output = output or alignment.with_suffix('.peaks.csv')
    ids = read_feature_ids(feature_ids) if feature_ids else None
    positions = read_run_order(run_order) if run_order else None
    mzml_dir = mzml_dir or alignment.parent / 'xml'
    blank_paths = read_blank_paths(blank_list, mzml_dir) if blank_list else []
    db = PyDX(alignment)
    if ids is None:
        ids = db.feature_ids
    else:
        unknown = set(ids).difference(db.feature_ids)
        if unknown:
            raise click.ClickException(f'Unknown feature IDs: {sorted(unknown)}')

    paths, names = sample_files(db, mzml_dir)
    blanks = {}
    for path in blank_paths:
        name = path.stem
        if name in names or name in blanks:
            raise click.ClickException(f'Duplicate sample identifier: {name}')
        if any(path.samefile(p) for p in [*paths.values(), *blanks.values()]):
            raise click.ClickException(f'Sample file already included: {path}')
        blanks[name] = path
    inputs = [alignment, feature_ids, blank_list, run_order, *paths.values(), *blank_paths]
    if output.exists() and any(output.samefile(p) for p in inputs if p):
        raise click.ClickException('Output must be separate from the input files.')

    # An empty selection still produces a CSV header.
    with click.open_file(output, 'w', encoding='utf-8', atomic=True) as stream:
        for start in range(0, max(1, len(ids)), batch_size):
            peaks = db.get_peak_integrals(ids[start:start + batch_size], paths, extra_blanks=blanks, ppm=ppm)
            peaks['ppm'] = ppm
            peaks = peaks[list(EXPORT_COLUMNS)].rename(columns=EXPORT_COLUMNS)
            if positions is not None:
                samples = peaks.index.get_level_values('SampleIdentifier')
                peaks.insert(0, 'run_order', samples.map(positions).astype('Int64'))
            peaks.to_csv(stream, header=start == 0)


if __name__ == '__main__':
    main()
