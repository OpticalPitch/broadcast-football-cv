"""The product configs inline what they used to read from research configs (2026-12-02,
audit C3). This research test checks the inlined values still equal their source, so the
pre-labels stay the ones the T2 runs gave. Needs the `research` group."""

from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from bfcv.pipeline import load_config
from bfcv.team import HsvKMeansConfig
from bfcv.team_review import TeamReviewConfig

REPO = Path(__file__).resolve().parents[1]
REVIEWS = sorted(
    p for p in (REPO / "configs").glob("*.yaml") if "team_review" in yaml.safe_load(p.read_text())
)


def test_there_are_review_configs() -> None:
    assert len(REVIEWS) == 10


@pytest.mark.parametrize("path", REVIEWS, ids=lambda p: p.stem)
def test_the_inlined_detector_is_t2(path: Path) -> None:
    review = TeamReviewConfig.from_dict(path.stem, yaml.safe_load(path.read_text()))
    t2 = load_config(REPO / "configs" / "pipeline_rfdetr_t2.yaml")
    assert t2.detector is not None
    d = review.detector
    assert d.weights == t2.detector.weights
    assert d.resolution == t2.detector.resolution
    assert d.player == t2.detector.player
    assert d.tracker == t2.detector.tracker
    assert (d.seed, d.num_threads) == (t2.seed, t2.num_threads)
    # W3 (2026-12-02): the product scores the integrated control model, T2 the thesis one
    assert review.pitch_control is not None and review.pitch_control.model == "integrated"
    assert replace(review.pitch_control, model="logistic") == t2.pitch_control


@pytest.mark.parametrize("path", REVIEWS, ids=lambda p: p.stem)
def test_the_inlined_team_stage_is_the_thesis_one_with_two_clusters(path: Path) -> None:
    review = TeamReviewConfig.from_dict(path.stem, yaml.safe_load(path.read_text()))
    thesis = load_config(REPO / "configs" / "thesis_baseline.yaml").team
    assert isinstance(thesis, HsvKMeansConfig)
    assert review.team.crop == thesis.crop
    assert review.team.kmeans == replace(thesis.kmeans, n_clusters=2)
