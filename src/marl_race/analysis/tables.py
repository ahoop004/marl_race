"""Tabular exports for offline analysis."""
import csv
from zipfile import ZIP_DEFLATED, ZipFile


def table(path, rows, fields=None):
    with path.open('w', newline='') as stream:
        if rows or fields:
            writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def export(frames, output, *, tables=False, latex=False):
    """Only export requested tables. Preserve round-trip precision in numeric CSVs."""
    output.mkdir(parents=True, exist_ok=True)
    summaries = ('performance', 'team_performance', 'agent_performance', 'costs', 'learning_efficiency',
                 'maps', 'segments', 'map_weighted', 'continual_baselines', 'training_seed_variation')
    if not tables:
        with ZipFile(output / 'summary.zip', 'w', compression=ZIP_DEFLATED) as archive:
            for name in summaries:
                if name in frames and not frames[name].empty:
                    archive.writestr(name + '.csv', frames[name].to_csv(index=False))
    for name, frame in frames.items():
        if frame.empty:
            continue
        if tables or name == 'paired':
            frame.to_csv(output / f'{name}.csv', index=False)
        if latex and name in (*summaries, 'paired'):
            frame.to_latex(output / f'{name}.tex', index=False, escape=True)
