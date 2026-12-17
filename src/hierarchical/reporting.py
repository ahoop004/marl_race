"""Explicit CSV and SVG exports for hierarchical evaluation reports."""
import json
from pathlib import Path

from marl_race.analysis.tables import table
from marl_race.analysis.multiseed import columns, multi_seed_reports
from marl_race.analysis.statistics import _layer_reports, summarize, validation_best_fixed


def _write_csvs(tables, output, columns=None):
    for name, rows in tables.items():
        fields = columns[name] if columns else list(dict.fromkeys(key for row in rows for key in row))
        if fields:
            table(output / f'{name}.csv', rows, fields)


def write_reports(paths, output, *, figures=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    def render(index, episode, hierarchy, composition):
        if composition:
            for layer_index, (layer, view) in enumerate(_layer_reports(hierarchy)):
                suffix = f'{index}_{episode}' if layer is None else f'{index}_{episode}_layer{layer_index}'
                composition_svgs(view, output, suffix, layer=layer)
        elif hierarchy.get('trajectory'):
            trajectory_svg(hierarchy['trajectory'], output / f'trajectory_{index}_{episode}.svg')

    if figures:
        from hierarchical.figures import composition_heatmaps, composition_svgs, trajectory_svg
    result = summarize(paths, on_episode=render if figures else None)
    _write_csvs(result, output)
    if not figures:
        return result
    composition_heatmaps(output, 'composition_geometry', 'Mean absolute coefficient by geometry',
              result.get('composition_geometry', []), 'geometry', 'adapter', 'mean_absolute_coefficient')
    composition_heatmaps(output, 'composition_covariance', 'Coefficient covariance',
              (row for row in result.get('composition_covariance', []) if row['scope'] == 'method'),
              'source', 'target', 'covariance')
    influence = [row for row in result.get('composition_layer_influence', []) if row['scope'] == 'method']
    composition_heatmaps(output, 'composition_layer_influence', 'Mean residual norms by layer',
              ({**row, 'measurement': row['measurement'].removeprefix('weighted_norm/')}
               for row in influence if row['measurement'] != 'relative_norm'),
              'layer', 'measurement', 'mean')
    composition_heatmaps(output, 'composition_relative_influence', 'Mean residual norm relative to base output',
              (row for row in influence if row['measurement'] == 'relative_norm'),
              'layer', 'measurement', 'mean')
    return result


def write_multi_seed_reports(paths, output):
    Path(output).mkdir(parents=True, exist_ok=True)
    tables = multi_seed_reports(paths)
    _write_csvs(tables, Path(output), columns())
    return tables


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reports', nargs='+')
    parser.add_argument('--output', required=True)
    parser.add_argument('--figures', action='store_true')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--best-fixed', action='store_true', help='Select a fixed skill using composite validation reports only')
    mode.add_argument('--multi-seed', action='store_true', help='Aggregate continual_results.json or Ray results.json files')
    args = parser.parse_args()
    if args.best_fixed:
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=True)
        (output / 'best_fixed.json').write_text(json.dumps(validation_best_fixed(args.reports), indent=2))
    elif args.multi_seed:
        write_multi_seed_reports(args.reports, args.output)
    else:
        write_reports(args.reports, args.output, figures=args.figures)
