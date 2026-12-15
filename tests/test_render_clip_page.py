"""The clip viewer's page (``bfcv.render.clip_page``; ``docs/plans/ACTIVE.md`` section
5.14): one payload row per MP4 frame, timeline runs that partition the range, no network
request, provenance on the page."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from clip_fixture import NO_CALIB, make_run

from bfcv.render import clip_page as cp
from bfcv.render import clip_view as cv
from bfcv.render.theme import DARK


@pytest.fixture(scope="module")
def view(tmp_path_factory: pytest.TempPathFactory) -> cv.RunView:
    result, videos, reg = make_run(tmp_path_factory.mktemp("page"))
    return cv.load_run(result.run_dir, videos, reg)


def payload_of(html: str) -> dict:
    m = re.search(r'<script type="application/json" id="data">(.*?)</script>', html, re.S)
    assert m
    return json.loads(m.group(1).replace("<\\/", "</"))


def test_payload_has_one_row_per_frame(view: cv.RunView) -> None:
    ovs = cv.overlays(view, 1, 75)
    d = cp.page_payload(view, ovs)
    assert d["fps"] == 25.0 and d["n"] == 75
    assert d["frames"] == list(range(1, 76))
    for key in ("t", "people", "ball", "calib", "ctrl"):
        assert len(d[key]) == 75, key


def test_payload_people_only_with_pitch_metres(view: cv.RunView) -> None:
    d = cp.page_payload(view, cv.overlays(view, 1, 75))
    k = NO_CALIB[0] - 1
    assert d["people"][k] == [] and d["ball"][k] is None and d["calib"][k] == 0
    assert len(d["people"][9]) == 4 and d["calib"][9] == 1
    track, team, x, y = d["people"][9][0]
    assert team == "A" and 0 <= x <= 105 and 0 <= y <= 68


def test_payload_marks_the_controller(view: cv.RunView) -> None:
    ovs = cv.overlays(view, 1, 75)
    d = cp.page_payload(view, ovs)
    assert d["ctrl"][9] == ovs[9].controller is not None


def test_timeline_runs_partition_the_range(view: cv.RunView) -> None:
    d = cp.page_payload(view, cv.overlays(view, 1, 75))
    names = [r["name"] for r in d["rows"]]
    assert names == ["View", "Possession", "Ball", "Calibration", "Evidence"]
    for row in d["rows"]:
        runs = row["runs"]
        assert runs[0][0] == 0 and runs[-1][1] == 75, row["name"]
        assert all(a[1] == b[0] for a, b in zip(runs, runs[1:], strict=False)), row["name"]
    assert d["cuts"] == [30, 45]


def test_possession_runs_match_the_spans_export(view: cv.RunView) -> None:
    d = cp.page_payload(view, cv.overlays(view, 1, 75))
    runs = next(r["runs"] for r in d["rows"] if r["name"] == "Possession")
    spans = view.spans
    assert [(a, b) for a, b, _ in runs] == [
        (int(f) - 1, int(last))
        for f, last in zip(spans["first_frame"], spans["last_frame"], strict=True)
    ]


def test_possession_runs_name_non_live_views(view: cv.RunView) -> None:
    d = cp.page_payload(view, cv.overlays(view, 1, 75))
    runs = next(r["runs"] for r in d["rows"] if r["name"] == "Possession")
    assert ("not_live" in {c for _, _, c in runs}) and ("A" in {c for _, _, c in runs})


def test_payload_of_a_range_counts_from_its_first_frame(view: cv.RunView) -> None:
    d = cp.page_payload(view, cv.overlays(view, 40, 60))
    assert d["first"] == 40 and d["n"] == 21 and d["cuts"] == [6]


def test_page_is_self_contained(view: cv.RunView) -> None:
    html = cp.page_html(view, cv.overlays(view, 1, 75), "clip.mp4", DARK)
    assert '<video id="video" src="clip.mp4"' in html
    assert "http://" not in html and "https://" not in html
    assert "NaN" not in html.split('id="data">')[1].split("</script>")[0]
    assert payload_of(html)["n"] == 75
    assert "frame=(\\d+)" in html  # a link can open one frame


def test_page_states_status_and_scope(view: cv.RunView) -> None:
    html = cp.page_html(view, cv.overlays(view, 1, 75), "clip.mp4", DARK)
    assert "research-only" in html
    assert "not for redistribution" in html
    assert "whole run" in html.lower()
    assert "track id" in html.lower()


def test_page_without_possession(tmp_path: Path) -> None:
    result, videos, reg = make_run(tmp_path, possession=False)
    v = cv.load_run(result.run_dir, videos, reg)
    ovs = cv.overlays(v, 1, 75)
    d = cp.page_payload(v, ovs)
    poss = next(r["runs"] for r in d["rows"] if r["name"] == "Possession")
    assert poss == [[0, 30, "not_run"], [30, 45, "not_run"], [45, 75, "not_run"]]
    html = cp.page_html(v, ovs, "clip.mp4", DARK)
    assert "Possession not run" in html


def test_page_with_redistribution_allowed(tmp_path: Path) -> None:
    result, videos, reg = make_run(tmp_path, redistribution="yes-written")
    v = cv.load_run(result.run_dir, videos, reg)
    html = cp.page_html(v, cv.overlays(v, 1, 5), "clip.mp4", DARK)
    assert "not for redistribution" not in html
