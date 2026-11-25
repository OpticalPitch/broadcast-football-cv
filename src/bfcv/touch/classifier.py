"""B5: a learned touch detector over per-frame features, scored out of fold.

A model gives every frame of a label window a score; a detected touch is a peak of the
score at a threshold or more. Whole clips (or whole matches) are held out: the model
that scores a clip was not trained on it, and the threshold used on it was picked on
out-of-fold scores of the training clips only. scikit-learn is used only by
``HistGbFrameClassifier``. Frame indices are 1-based.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.ensemble import HistGradientBoostingClassifier

from bfcv.interfaces import FrameClassifier
from bfcv.touch.config import ClassifierConfig, ContactConfig, HistGbConfig
from bfcv.touch.contact import candidate_frames
from bfcv.touch.contact_eval import Detection, count_clip, f1_score, pool
from bfcv.touch.labels import TouchLabel, TouchWindow

# One row per window frame. fold is the held-out unit the frame was scored in, threshold
# the score threshold used on that unit, target True within the label radius of a touch.
SCORE_COLUMNS = [
    "split",
    "clip_id",
    "action_class",
    "frame_idx",
    "fold",
    "threshold",
    "score",
    "target",
]


class HistGbFrameClassifier:
    """Gradient-boosted trees on histograms; NaN features are handled by the trees."""

    def __init__(self, cfg: HistGbConfig) -> None:
        self._cfg = cfg
        self._model: HistGradientBoostingClassifier | None = None

    def fit(self, x: NDArray[np.float64], y: NDArray[np.bool_]) -> None:
        self._model = HistGradientBoostingClassifier(
            max_iter=self._cfg.max_iter,
            learning_rate=self._cfg.learning_rate,
            max_leaf_nodes=self._cfg.max_leaf_nodes,
            min_samples_leaf=self._cfg.min_samples_leaf,
            l2_regularization=self._cfg.l2_regularization,
            class_weight=self._cfg.class_weight,
            random_state=self._cfg.random_state,
            early_stopping=False,
        )
        self._model.fit(x, y)

    def score(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        if self._model is None:
            raise RuntimeError("HistGbFrameClassifier.score before fit")
        positive = list(self._model.classes_).index(True)
        return self._model.predict_proba(x)[:, positive].astype(np.float64)


@dataclass(frozen=True)
class ClipFrames:
    """The frames of one clip's label window, as the classifier sees them.

    Attributes:
        clip_id: clip identifier.
        group: the unit the clip is held out with (the clip itself, or its match).
        window: the labelled frame window, inclusive.
        labels: its touch labels, ascending by frame.
        frame_idx: (T,) int64, consecutive frames of the window, ascending.
        x: (T, F) float64 feature rows, NaN where a feature is missing.
        y: (T,) bool targets.
    """

    clip_id: str
    group: str
    window: TouchWindow
    labels: Sequence[TouchLabel]
    frame_idx: NDArray[np.int64]
    x: NDArray[np.float64]
    y: NDArray[np.bool_]


@dataclass(frozen=True)
class ClipScores:
    """Out-of-fold result of one clip.

    Attributes:
        clip_id: clip identifier.
        fold: the held-out unit the clip was scored in.
        threshold: score threshold picked on the training units of that fold.
        score: (T,) score per window frame.
        peaks: indices into the clip's ``frame_idx`` of the detected touches, ascending.
    """

    clip_id: str
    fold: str
    threshold: float
    score: NDArray[np.float64]
    peaks: NDArray[np.int64]


def score_peaks(
    frame_idx: NDArray[np.int64], score: NDArray[np.float64], threshold: float, nms_radius: int
) -> NDArray[np.int64]:
    """Indices into ``frame_idx`` of the score peaks at ``threshold`` or more.

    The peak rule is that of the trajectory change (``candidate_frames``): no larger
    value within ``nms_radius`` frames, the middle frame of a run of equal values.
    """
    rule = ContactConfig(
        half_window=0, min_samples=0, min_change=threshold, nms_radius=nms_radius, max_bridge=0
    )
    return candidate_frames(frame_idx, score, rule)


def pick_threshold(
    clips: Sequence[ClipFrames], scores: Sequence[NDArray[np.float64]], cfg: ClassifierConfig
) -> float:
    """The threshold of ``cfg.threshold_grid`` with the best F1 over the given clips.

    Args:
        clips: the clips the threshold may be chosen on.
        scores: (T,) score per clip, each from a model not trained on that clip.
        cfg: protocol settings.

    Returns:
        The threshold whose score peaks, matched to the labels within
        ``cfg.threshold_radius`` frames and pooled over the clips, give the highest F1;
        of equal ones the lowest.
    """
    best, best_f1 = cfg.threshold_grid[0], -1.0
    radius = cfg.threshold_radius
    for threshold in cfg.threshold_grid:
        counts = []
        for clip, score in zip(clips, scores, strict=True):
            peaks = score_peaks(clip.frame_idx, score, threshold, cfg.nms_radius)
            found = [Detection(int(f), None) for f in clip.frame_idx[peaks]]
            counts.append(count_clip(clip.window, clip.labels, found, (radius,)))
        c = pool(counts)
        f1 = f1_score(c.n_matched.get(radius, 0), c.n_detections.get(radius, 0), c.n_labels)
        if f1 > best_f1:
            best, best_f1 = threshold, f1
    return best


def _fit_and_score(
    train: Sequence[ClipFrames],
    test: Sequence[ClipFrames],
    make_model: Callable[[], FrameClassifier],
) -> list[NDArray[np.float64]]:
    model = make_model()
    model.fit(np.concatenate([c.x for c in train]), np.concatenate([c.y for c in train]))
    return [model.score(c.x) for c in test]


def inner_folds(groups: Sequence[str], n_folds: int) -> list[list[str]]:
    """The distinct groups dealt into at most ``n_folds`` folds in sorted order."""
    units = sorted(set(groups))
    n = min(n_folds, len(units))
    return [units[i::n] for i in range(n)]


def held_out_scores(
    clips: Sequence[ClipFrames], make_model: Callable[[], FrameClassifier], cfg: ClassifierConfig
) -> list[ClipScores]:
    """Score every clip with a model and a threshold that never saw its group.

    For each group in turn: the other groups are the training clips. They are dealt
    into ``cfg.inner_folds`` folds by group, each scored by a model trained on the
    others, and the threshold is picked on those scores (``pick_threshold``). A model
    trained on all training clips then scores the held-out group, and the peaks of that
    score at the threshold are its detected touches.

    Args:
        clips: all clips, each with the group it is held out with.
        make_model: returns a new untrained model.
        cfg: protocol settings.

    Returns:
        One ``ClipScores`` per clip, in the order of ``clips``.
    """
    if len({c.group for c in clips}) < 3:
        raise ValueError("held_out_scores needs at least three groups of clips")
    out: dict[str, ClipScores] = {}
    for group in sorted({c.group for c in clips}):
        train = [c for c in clips if c.group != group]
        test = [c for c in clips if c.group == group]
        inner_score: dict[str, NDArray[np.float64]] = {}
        for fold in inner_folds([c.group for c in train], cfg.inner_folds):
            fit_on = [c for c in train if c.group not in fold]
            score_on = [c for c in train if c.group in fold]
            for clip, score in zip(
                score_on, _fit_and_score(fit_on, score_on, make_model), strict=True
            ):
                inner_score[clip.clip_id] = score
        threshold = pick_threshold(train, [inner_score[c.clip_id] for c in train], cfg)
        for clip, score in zip(test, _fit_and_score(train, test, make_model), strict=True):
            peaks = score_peaks(clip.frame_idx, score, threshold, cfg.nms_radius)
            out[clip.clip_id] = ClipScores(clip.clip_id, group, threshold, score, peaks)
    return [out[c.clip_id] for c in clips]


def fit_final(
    clips: Sequence[ClipFrames], make_model: Callable[[], FrameClassifier], cfg: ClassifierConfig
) -> tuple[FrameClassifier, float]:
    """The model and threshold for clips outside the labelled ones (E1).

    The protocol of ``held_out_scores`` with every group on the training side: the
    groups are dealt into ``cfg.inner_folds`` folds, each scored by a model trained on
    the others, the threshold is picked on those scores, and the model is trained on
    all clips. A new clip then gets what a held-out group gets in ``held_out_scores``.

    Returns:
        The model trained on all clips, and the threshold.
    """
    if len({c.group for c in clips}) < 2:
        raise ValueError("fit_final needs at least two groups of clips")
    inner_score: dict[str, NDArray[np.float64]] = {}
    for fold in inner_folds([c.group for c in clips], cfg.inner_folds):
        fit_on = [c for c in clips if c.group not in fold]
        score_on = [c for c in clips if c.group in fold]
        for clip, score in zip(score_on, _fit_and_score(fit_on, score_on, make_model), strict=True):
            inner_score[clip.clip_id] = score
    threshold = pick_threshold(clips, [inner_score[c.clip_id] for c in clips], cfg)
    model = make_model()
    model.fit(np.concatenate([c.x for c in clips]), np.concatenate([c.y for c in clips]))
    return model, threshold


APPLIED_FOLD = "applied"


def score_clip(
    model: FrameClassifier, threshold: float, clip: ClipFrames, nms_radius: int
) -> ClipScores:
    """Score a clip with a fitted model (``fit_final``); its fold is ``applied``."""
    score = model.score(clip.x)
    return ClipScores(
        clip.clip_id,
        APPLIED_FOLD,
        threshold,
        score,
        score_peaks(clip.frame_idx, score, threshold, nms_radius),
    )


def with_columns(clip: ClipFrames, columns: Sequence[int], group: str) -> ClipFrames:
    """The clip with only the given feature columns and another held-out group."""
    return replace(clip, x=clip.x[:, list(columns)], group=group)


def score_rows(split: str, action_class: str, clip: ClipFrames, scores: ClipScores) -> pd.DataFrame:
    """The out-of-fold scores of one clip as ``SCORE_COLUMNS`` rows."""
    return pd.DataFrame(
        {
            "split": split,
            "clip_id": clip.clip_id,
            "action_class": action_class,
            "frame_idx": clip.frame_idx,
            "fold": scores.fold,
            "threshold": scores.threshold,
            "score": scores.score,
            "target": clip.y,
        }
    )[SCORE_COLUMNS]
