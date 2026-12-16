"""Offline map-edit annotations indexed by absolute Frenet s (meters)."""
from bisect import bisect_right
from functools import cache
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import yaml

from utils.centerline import prepare_centerline_geometry
from utils.map_loader import MapLoader

FEATURES = ('straight', 'sweeper', 'hairpin', 'chicane', 's_curve',
            'slight_left', 'slight_right', 'left', 'right', 'hard_left', 'hard_right', 'other', 'unknown')


class Characteristics:
    def __init__(self, data):
        if data['schema_version'] != '1.0.0' or type(data['closed']) is not bool:
            raise ValueError('Unsupported map characteristics schema')
        self.closed = data['closed']
        length = self.length = data['global_metrics']['length_m']
        self.provenance = {k: v for k, v in data.items() if k != 'segments'}
        self.segments = sorted((dict(row) for row in data['segments']), key=lambda row: row['start_m'])
        if not self.segments or not math.isfinite(length) or length <= 0:
            raise ValueError('Invalid track length or empty segmentation')
        self.starts = [r['start_m'] for r in self.segments]
        self.entries = {name: [] for name in FEATURES}
        ids = set()
        for i, row in enumerate(self.segments):
            start, end = row['start_m'], row['end_m']
            stop = (self.starts[i+1] if i+1 < len(self.starts)
                    else length + (self.starts[0] if self.closed else 0))
            seam = row['crosses_seam']
            if not (type(seam) is bool and 0 <= start < length and 0 <= end <= length and stop > start
                    and (self.closed or (not seam and self.starts[0] == 0))
                    and math.isclose(end + (length if seam else 0), stop, abs_tol=1e-7)
                    and row['length_m'] > 0 and math.isclose(row['length_m'], stop-start, abs_tol=1e-7)
                    and row['id'] not in ids and math.isfinite(row['severity'])):
                raise ValueError(f'Invalid segment or incomplete coverage at {start} m')
            ids.add(row['id'])
            if row['type'] not in FEATURES:
                row['type'] = 'unknown'
            self.entries[row['type']].append(start)

    def index(self, s):
        if not math.isfinite(s):
            raise ValueError('Position must be finite')
        if self.closed:
            s %= self.length
        elif not 0 <= s <= self.length:
            raise ValueError('Position outside open centerline')
        return (bisect_right(self.starts, s) - 1) % len(self.starts)

    def distance_to_entry(self, s, feature):
        """Strictly next entry, even when already inside that feature."""
        entries = self.entries.get(feature)
        if not entries:
            return None
        if self.closed:
            s %= self.length
        i = bisect_right(entries, s)
        if i < len(entries):
            return entries[i] - s
        return self.length - s + entries[0] if self.closed else None

    def lookup(self, s):
        i = self.index(s)
        row = self.segments[i]
        upcoming = self.segments[(i+1) % len(self.starts)] if self.closed or i+1 < len(self.starts) else {}
        entered = (s - row['start_m']) % self.length if self.closed else s - row['start_m']
        remaining = max(0., row['length_m'] - entered)
        return dict(segment_id=row['id'], feature=row['type'], severity=row['severity'],
                    directions=row['directions'], segment_length_m=row['length_m'],
                    since_entry_m=entered, to_exit_m=remaining, next_segment_id=upcoming.get('id'),
                    next_feature=upcoming.get('type'), next_severity=upcoming.get('severity'),
                    to_next_entry_m=remaining if upcoming else None)


@cache
def load_characteristics(path):
    path = Path(path)
    sidecar = path.with_name(path.stem + '_characteristics.json')
    if not sidecar.is_file():
        return None
    data = json.loads(sidecar.read_text())
    result = data.pop('result_sha256')
    encoded = json.dumps(data, indent=2, allow_nan=False, sort_keys=True) + '\n'
    if hashlib.sha256(encoded.encode()).hexdigest() != result:
        raise ValueError(f'Invalid result checksum for {sidecar}')
    data['result_sha256'] = result
    track = Characteristics(data)
    if data['map_id'] != path.stem:
        raise ValueError(f'Wrong map in {sidecar}')
    # Match map-edit's ordered frame, XY and optional wall digest. Length alone
    # cannot detect a shifted starting waypoint or reversed traversal.
    meta = yaml.load(path.read_text(), Loader=getattr(yaml, 'CSafeLoader', yaml.SafeLoader))
    frame = np.asarray([meta['resolution'], *meta['origin']], dtype='<f8')
    points = MapLoader._load_centerline(path.with_name(path.stem + '_centerline.csv'))[:, :2]
    digest = hashlib.sha256(frame.tobytes() + points.astype('<f8').tobytes())
    walls = path.with_name(path.stem + '_walls.csv')
    if walls.is_file():
        digest.update(walls.read_bytes())
    geometry = prepare_centerline_geometry(points)
    if (digest.hexdigest() != data['source_geometry_sha256'] or geometry.closed != track.closed
            or not math.isclose(geometry.total_length, track.length, abs_tol=1e-5)):
        raise ValueError(f'Centerline mismatch for {sidecar}')
    track.points = points
    return track


def for_environment(env):
    track = load_characteristics(env.yaml_path)
    if track and (env.centerline_points is None or
                  not np.array_equal(track.points, env.centerline_points[:, :2])):
        raise ValueError(f'Runtime centerline differs from {env.yaml_path}')
    return track
