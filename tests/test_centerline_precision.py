"""The longitudinal coordinate stays float64 up to observation assembly."""
import json
from pathlib import Path

import numpy as np
import pytest

from env.centerline_state import CenterlineProgressTracker, CenterlineRuntimeState, parse_finish_line
from utils.centerline import prepare_centerline_geometry, project_to_centerline
from utils.map_loader import MapLoader
from utils.track_preview import TrackPreviewGeometry, build_track_preview_cache_key


def test_csv_runtime_and_projection_preserve_sub_float32_offsets(tmp_path):
    path = tmp_path / "track_centerline.csv"
    x = 123.000000123
    points = np.array([[x, 0., 0.], [x + 1, 0., 0.], [x + 2, 0., 0.]])
    np.savetxt(path, points, delimiter=",", header="x,y,theta", comments="")
    loaded = MapLoader._load_centerline(path)
    state = CenterlineRuntimeState()
    state.set_centerline(loaded)
    assert loaded.dtype == state.points.dtype == np.float64
    np.testing.assert_array_equal(state.points, points)

    tracker = CenterlineProgressTracker(["ego"])
    geometry = tracker.prepare_geometry(state.points)
    assert all(a.dtype == np.float64 for a in (
        geometry.points, geometry.segment_starts, geometry.segment_vectors,
        geometry.segment_lengths, geometry.arc_lengths,
    ))
    zeros = np.zeros(1)
    position = x + 0.99999999
    facts = tracker.update(state.points, np.array([position]), np.array([0.123456789]),
                           zeros, zeros, zeros, {"ego": 0})["ego"]
    assert facts["s"] == pytest.approx(position - x, abs=1e-13)
    assert facts["s"] < 1
    assert facts["d"] == pytest.approx(0.123456789, abs=1e-13)
    gate = parse_finish_line({"start": [x, -1], "end": [x, 1], "direction": [1, 0]})
    assert gate["start"][0] == x


def test_distance_accumulation_and_open_endpoint():
    x = np.arange(10001, dtype=np.float64) / 10
    geometry = prepare_centerline_geometry(np.column_stack((x, np.zeros_like(x))))
    assert not geometry.closed
    np.testing.assert_allclose(geometry.arc_lengths, x, rtol=0, atol=1e-11)
    end = project_to_centerline(geometry, geometry.points[-1], 0.)
    assert end.arc_length == 1000. and end.progress == 1.


def test_closed_seam_from_last_edge():
    geometry = prepare_centerline_geometry(np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]]))
    hit = project_to_centerline(geometry, geometry.points[0], 0., last_index=3, search_window=0)
    assert hit.arc_length == hit.progress == 0.
    before = project_to_centerline(geometry, [0., 1e-9], 0., last_index=3)
    assert before.arc_length == pytest.approx(4. - 1e-9, abs=1e-14)


def test_preview_cache_and_observation_precision():
    points = np.array([[100., 0.], [101., 0.], [102., 0.], [103., 0.]])
    shifted = points + [1e-8, 0.]
    args = dict(map_identity="track", walls=None, spacing=.25)
    assert build_track_preview_cache_key(centerline=points, **args) != build_track_preview_cache_key(
        centerline=shifted, **args)
    preview = TrackPreviewGeometry.build(shifted, None, spacing=.25)
    assert preview.points.dtype == preview.curvature.dtype == np.float64
    assert preview.points[0, 0] == shifted[0, 0]
    values = preview.preview(shifted[0], 3)
    assert values["width"].dtype == values["curvature"].dtype == np.float32


@pytest.mark.parametrize("folder", ["maps", "maps_generated"])
def test_shipped_characterization_boundaries_project_to_recorded_distances(folder):
    root = Path(__file__).resolve().parents[1] / folder
    reports = sorted(root.rglob("*_characteristics.json"))
    assert reports
    for report in reports:
        data = json.loads(report.read_text())
        csv_path = report.with_name(report.name.removesuffix("_characteristics.json") + "_centerline.csv")
        geometry = prepare_centerline_geometry(MapLoader._load_centerline(csv_path))
        assert geometry.closed == data["closed"], report
        assert geometry.total_length == pytest.approx(data["global_metrics"]["length_m"], abs=1e-10), report
        for segment in data["segments"]:
            s = segment["start_m"]
            index = np.searchsorted(geometry.arc_lengths, s, side="right") - 1
            fraction = (s - geometry.arc_lengths[index]) / geometry.segment_lengths[index]
            point = geometry.segment_starts[index] + fraction * geometry.segment_vectors[index]
            hit = project_to_centerline(geometry, point, 0., last_index=index, search_window=2)
            assert hit.arc_length == pytest.approx(s, abs=1e-10), (report, segment["id"])
