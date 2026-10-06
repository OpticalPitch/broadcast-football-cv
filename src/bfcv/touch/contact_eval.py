"""Score detected touches against the hand labels (B3): timing and attribution.

Detections and labels of a clip are matched one to one by ascending frame distance,
within a radius. A clip is labelled exhaustively inside its window, so a detection in
the window without a label is a false positive. A detection up to the radius outside
the window may still match a label at the window's edge; unmatched there, it is not
counted at all. Counts are taken per clip and pooled before any ratio.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, fields

import pandas as pd

from bfcv.io import ClipInfo
from bfcv.touch.config import (
    AttributionPassRule,
    ClassifierPassRule,
    ContactPassRule,
    RestKickPassRule,
)
from bfcv.touch.labels import TouchLabel, TouchWindow

CHECK = "touch"
# Event type of a label, from its place among the clip's labels in frame order: the
# first is the set-piece kick, the second the first contact after it.
EVENTS = ("kick", "first_contact", "later")


@dataclass(frozen=True)
class Detection:
    """One detected touch: its frame and the player it is attributed to, if any."""

    frame_idx: int
    track_id: int | None


def detections_by_clip(touches: pd.DataFrame) -> dict[str, list[Detection]]:
    """The rows of a touch table (``bfcv.touch.contact.TOUCH_COLUMNS``) per ``clip_id``."""
    out: dict[str, list[Detection]] = {}
    for r in touches.itertuples(index=False):
        track_id = None if pd.isna(r.track_id) else int(r.track_id)
        out.setdefault(str(r.clip_id), []).append(Detection(int(r.frame_idx), track_id))
    return out


@dataclass
class ContactCounts:
    """Counts of one clip, or pooled over clips; dicts are keyed by the radius in frames.

    Attributes:
        n_labels: labelled touches.
        n_labels_by_part: the same per labelled body part.
        n_detections: detections that count: inside the window, or matched.
        n_matched: labels matched to a detection.
        n_matched_by_part: the same per labelled body part.
        n_attr_scored: matched labels that carry a ``track_id``.
        n_attr_right: of those, detections attributed to that player.
        n_labels_by_event, n_matched_by_event, n_attr_scored_by_event,
        n_attr_right_by_event: the same per event type (``EVENTS``).
    """

    n_labels: int = 0
    n_labels_by_part: dict[str, int] = field(default_factory=dict)
    n_detections: dict[int, int] = field(default_factory=dict)
    n_matched: dict[int, int] = field(default_factory=dict)
    n_matched_by_part: dict[int, dict[str, int]] = field(default_factory=dict)
    n_attr_scored: dict[int, int] = field(default_factory=dict)
    n_attr_right: dict[int, int] = field(default_factory=dict)
    n_labels_by_event: dict[str, int] = field(default_factory=dict)
    n_matched_by_event: dict[int, dict[str, int]] = field(default_factory=dict)
    n_attr_scored_by_event: dict[int, dict[str, int]] = field(default_factory=dict)
    n_attr_right_by_event: dict[int, dict[str, int]] = field(default_factory=dict)


def _add(total: dict, value: dict) -> None:
    for key, n in value.items():
        if isinstance(n, dict):
            _add(total.setdefault(key, {}), n)
        else:
            total[key] = total.get(key, 0) + n


def pool(counts: Sequence[ContactCounts]) -> ContactCounts:
    """The sum of the counts of several clips."""
    out = ContactCounts()
    for c in counts:
        for f in fields(ContactCounts):
            value = getattr(c, f.name)
            if isinstance(value, dict):
                _add(getattr(out, f.name), value)
            else:
                setattr(out, f.name, getattr(out, f.name) + value)
    return out


def match(
    label_frames: Sequence[int], detection_frames: Sequence[int], radius: int
) -> list[tuple[int, int]]:
    """One-to-one pairs ``(label index, detection index)`` within ``radius`` frames.

    Pairs are taken by ascending frame distance; equal distances by label, then by
    detection, so the result does not depend on the input order of equal frames.
    """
    pairs = sorted(
        (abs(lf - df), i, j)
        for i, lf in enumerate(label_frames)
        for j, df in enumerate(detection_frames)
        if abs(lf - df) <= radius
    )
    used_labels: set[int] = set()
    used_detections: set[int] = set()
    out = []
    for _, i, j in pairs:
        if i not in used_labels and j not in used_detections:
            used_labels.add(i)
            used_detections.add(j)
            out.append((i, j))
    return out


def count_clip(
    window: TouchWindow,
    labels: Sequence[TouchLabel],
    detections: Sequence[Detection],
    radii: Sequence[int],
) -> ContactCounts:
    """Counts of one clip.

    Args:
        window: the labelled frame window, inclusive.
        labels: its touch labels, ascending by frame (as ``load_touches`` gives them).
        detections: detected touches of the clip, on any frame.
        radii: matching radii in frames.
    """
    c = ContactCounts(n_labels=len(labels))
    event = [EVENTS[min(i, len(EVENTS) - 1)] for i in range(len(labels))]
    for t, e in zip(labels, event, strict=True):
        c.n_labels_by_part[t.body_part] = c.n_labels_by_part.get(t.body_part, 0) + 1
        c.n_labels_by_event[e] = c.n_labels_by_event.get(e, 0) + 1
    in_window = [window.start_frame <= d.frame_idx <= window.end_frame for d in detections]
    for r in radii:
        pairs = match([t.frame_idx for t in labels], [d.frame_idx for d in detections], r)
        matched_outside = sum(not in_window[j] for _, j in pairs)
        c.n_detections[r] = sum(in_window) + matched_outside
        c.n_matched[r] = len(pairs)
        by_part = c.n_matched_by_part.setdefault(r, {})
        by_event = c.n_matched_by_event.setdefault(r, {})
        scored = c.n_attr_scored_by_event.setdefault(r, {})
        right = c.n_attr_right_by_event.setdefault(r, {})
        c.n_attr_scored[r] = c.n_attr_right[r] = 0
        for i, j in pairs:
            label, e = labels[i], event[i]
            by_part[label.body_part] = by_part.get(label.body_part, 0) + 1
            by_event[e] = by_event.get(e, 0) + 1
            if label.track_id is not None:
                ok = detections[j].track_id == label.track_id
                c.n_attr_scored[r] += 1
                c.n_attr_right[r] += ok
                scored[e] = scored.get(e, 0) + 1
                right[e] = right.get(e, 0) + ok
    return c


def _ratio(a: int, b: int) -> float:
    return a / b if b else float("nan")


def f1_score(n_matched: int, n_detections: int, n_labels: int) -> float:
    """Harmonic mean of precision and recall; NaN without a detection and without a label."""
    return _ratio(2 * n_matched, n_detections + n_labels)


def _pct(a: int, b: int) -> str:
    return "   n/a" if b == 0 else f"{100 * a / b:5.1f}%"


def _row(scope: str, c: ContactCounts, radii: Sequence[int], parts: Sequence[str]) -> str:
    cells = [f"{c.n_labels:6d}", f"{c.n_detections.get(max(radii), 0):6d}"]
    for r in radii:
        cells += [
            _pct(c.n_matched.get(r, 0), c.n_detections.get(r, 0)),
            _pct(c.n_matched.get(r, 0), c.n_labels),
            _pct(c.n_attr_right.get(r, 0), c.n_attr_scored.get(r, 0)),
        ]
    r = max(radii)
    cells += [
        _pct(c.n_matched_by_part.get(r, {}).get(p, 0), c.n_labels_by_part.get(p, 0)) for p in parts
    ]
    return f"{scope:24s} " + " ".join(cells)


def summary_lines(
    runs: Sequence[tuple[ClipInfo, ContactCounts]], radii: Sequence[int]
) -> list[str]:
    """A row per clip, per action class and over all clips.

    Columns: labels, detections, then per radius precision, recall and attribution
    accuracy (of the matched labels with a player id), then recall per labelled body
    part at the largest radius.
    """
    total = pool([c for _, c in runs])
    parts = sorted(total.n_labels_by_part)
    names = ["labels", "dets"]
    for r in radii:
        names += [f"prec{r}", f"rec{r}", f"attr{r}"]
    names += [p[:6] for p in parts]
    lines = [f"{'scope':24s} " + " ".join(f"{n:>6s}" for n in names)]
    for clip, counts in runs:
        lines.append(_row(f"{clip.clip_id} {clip.action_class[:12]}", counts, radii, parts))
    for action in sorted({clip.action_class for clip, _ in runs}):
        pooled = pool([c for clip, c in runs if clip.action_class == action])
        lines.append(_row(f"ALL {action}", pooled, radii, parts))
    lines.append(_row("ALL", total, radii, parts))
    return lines


def event_lines(runs: Sequence[tuple[ClipInfo, ContactCounts]], radii: Sequence[int]) -> list[str]:
    """Recall and attribution per event type, a row per action class and over all clips.

    Columns per event (``EVENTS``): labels, then recall and attribution accuracy per
    radius. Precision has no event type: a detection without a label belongs to none.
    """
    names = [f"{prefix}{r}" for r in radii for prefix in ("rec", "attr")]
    head = f"{'scope':24s} " + "   ".join(
        f"{e:>13s} " + " ".join(f"{n:>6s}" for n in names) for e in EVENTS
    )
    lines = [head]
    scopes = [(f"ALL {a}", a) for a in sorted({clip.action_class for clip, _ in runs})]
    for scope, action in [*scopes, ("ALL", None)]:
        c = pool([c for clip, c in runs if action in (clip.action_class, None)])
        cells = []
        for e in EVENTS:
            n = c.n_labels_by_event.get(e, 0)
            part = [f"{n:13d}"]
            for r in radii:
                part.append(_pct(c.n_matched_by_event.get(r, {}).get(e, 0), n))
                part.append(
                    _pct(
                        c.n_attr_right_by_event.get(r, {}).get(e, 0),
                        c.n_attr_scored_by_event.get(r, {}).get(e, 0),
                    )
                )
            cells.append(" ".join(part))
        lines.append(f"{scope:24s} " + "   ".join(cells))
    return lines


def result_rows(
    runs: Sequence[tuple[ClipInfo, ContactCounts]], radii: Sequence[int]
) -> list[dict[str, object]]:
    """Results table rows (``check``, ``variant``, ``metric``, ``value``) per action and All."""
    scopes = {
        a: [c for clip, c in runs if clip.action_class == a]
        for a in sorted({clip.action_class for clip, _ in runs})
    }
    scopes["All"] = [c for _, c in runs]
    rows: list[dict[str, object]] = []
    for scope, counts in scopes.items():
        c = pool(counts)
        metrics: dict[str, float] = {"n_labels": c.n_labels}
        for r in radii:
            matched = c.n_matched.get(r, 0)
            metrics[f"n_detections_{r}"] = c.n_detections.get(r, 0)
            metrics[f"precision_{r}"] = _ratio(matched, c.n_detections.get(r, 0))
            metrics[f"recall_{r}"] = _ratio(matched, c.n_labels)
            metrics[f"attribution_{r}"] = _ratio(
                c.n_attr_right.get(r, 0), c.n_attr_scored.get(r, 0)
            )
            for part, n in sorted(c.n_labels_by_part.items()):
                metrics[f"recall_{part}_{r}"] = _ratio(
                    c.n_matched_by_part.get(r, {}).get(part, 0), n
                )
            for e in EVENTS:
                n = c.n_labels_by_event.get(e, 0)
                metrics[f"n_labels_{e}"] = n
                metrics[f"recall_{e}_{r}"] = _ratio(c.n_matched_by_event.get(r, {}).get(e, 0), n)
                metrics[f"attribution_{e}_{r}"] = _ratio(
                    c.n_attr_right_by_event.get(r, {}).get(e, 0),
                    c.n_attr_scored_by_event.get(r, {}).get(e, 0),
                )
        rows += [
            {"check": CHECK, "variant": scope, "metric": name, "value": float(value)}
            for name, value in metrics.items()
        ]
    return rows


def pass_rule_line(scope: str, c: ContactCounts, radius: int, rule: ContactPassRule) -> str:
    """One line with the three conditions of the pass rule and the verdict."""
    matched = c.n_matched.get(radius, 0)
    checks = [
        ("precision", matched, c.n_detections.get(radius, 0), rule.min_precision),
        ("recall", matched, c.n_labels, rule.min_recall),
        (
            "attribution",
            c.n_attr_right.get(radius, 0),
            c.n_attr_scored.get(radius, 0),
            rule.min_attribution,
        ),
    ]
    parts, met = [], True
    for name, a, b, bound in checks:
        ratio = _ratio(a, b)
        ok = bool(ratio >= bound)
        met = met and ok
        parts.append(f"{name} {100 * ratio:.1f}% (>= {100 * bound:.1f}%: {'yes' if ok else 'no'})")
    verdict = "met" if met else "NOT met"
    return f"pass rule {scope} +-{radius}: {', '.join(parts)} -> {verdict}"


def f1_rows(
    runs: Sequence[tuple[ClipInfo, ContactCounts]], radii: Sequence[int]
) -> list[dict[str, object]]:
    """Results table rows ``f1_<radius>`` per action and All, beside ``result_rows``."""
    scopes = {
        a: [c for clip, c in runs if clip.action_class == a]
        for a in sorted({clip.action_class for clip, _ in runs})
    }
    scopes["All"] = [c for _, c in runs]
    rows: list[dict[str, object]] = []
    for scope, counts in scopes.items():
        c = pool(counts)
        for r in radii:
            value = f1_score(c.n_matched.get(r, 0), c.n_detections.get(r, 0), c.n_labels)
            rows.append({"check": CHECK, "variant": scope, "metric": f"f1_{r}", "value": value})
    return rows


def classifier_pass_line(c: ContactCounts, rule: ClassifierPassRule) -> str:
    """One line with the three conditions of the classifier's pass rule and the verdict."""
    matched, dets = c.n_matched.get(rule.radius, 0), c.n_detections.get(rule.radius, 0)
    checks = [
        ("F1", f1_score(matched, dets, c.n_labels), rule.min_f1),
        ("precision", _ratio(matched, dets), rule.min_precision),
        ("recall", _ratio(matched, c.n_labels), rule.min_recall),
    ]
    parts, met = [], True
    for name, value, bound in checks:
        ok = bool(value >= bound)
        met = met and ok
        parts.append(f"{name} {100 * value:.1f}% (>= {100 * bound:.1f}%: {'yes' if ok else 'no'})")
    verdict = "met" if met else "NOT met"
    return f"pass rule All +-{rule.radius}: {', '.join(parts)} -> {verdict}"


def kick_recall(c: ContactCounts, radius: int) -> tuple[int, int]:
    """Set-piece kicks found within ``radius`` frames, and kicks labelled."""
    return c.n_matched_by_event.get(radius, {}).get("kick", 0), c.n_labels_by_event.get("kick", 0)


def rest_kick_pass_line(
    runs: Sequence[tuple[ClipInfo, ContactCounts]],
    baseline: Sequence[tuple[ClipInfo, ContactCounts]],
    rule: RestKickPassRule,
) -> str:
    """One line with the conditions of the kick-from-the-rest pass rule and the verdict.

    Kick recall per action class against its bound, and F1 over all clips against the
    F1 of ``baseline``, the classifier touches alone scored on the same clips.
    """
    r = rule.radius
    parts, met = [], True
    for action, bound in rule.min_kick_recall.items():
        found, n = kick_recall(pool([c for clip, c in runs if clip.action_class == action]), r)
        ok = bool(_ratio(found, n) >= bound)
        met = met and ok
        parts.append(f"kick {action} {found}/{n} (>= {100 * bound:.1f}%: {'yes' if ok else 'no'})")
    f1 = []
    for counts in (runs, baseline):
        c = pool([c for _, c in counts])
        f1.append(f1_score(c.n_matched.get(r, 0), c.n_detections.get(r, 0), c.n_labels))
    ok = bool(f1[0] >= f1[1])
    met = met and ok
    parts.append(f"F1 {100 * f1[0]:.1f}% (>= {100 * f1[1]:.1f}%: {'yes' if ok else 'no'})")
    return f"pass rule +-{r}: {', '.join(parts)} -> {'met' if met else 'NOT met'}"


def attribution_line(name: str, c: ContactCounts, radius: int) -> str:
    """Attribution accuracy over all matched labels with a player id and per event type."""
    cells = [f"all {_count_pct(c.n_attr_right.get(radius, 0), c.n_attr_scored.get(radius, 0))}"]
    for e in EVENTS:
        right = c.n_attr_right_by_event.get(radius, {}).get(e, 0)
        scored = c.n_attr_scored_by_event.get(radius, {}).get(e, 0)
        cells.append(f"{e} {_count_pct(right, scored)}")
    return f"{name}, right player at +-{radius}: " + "; ".join(cells)


def _count_pct(a: int, b: int) -> str:
    return f"{a}/{b}" + (f" ({100 * a / b:.1f}%)" if b else "")


def attribution_pass_line(
    c: ContactCounts, baseline: ContactCounts, rule: AttributionPassRule
) -> str:
    """One line with the two conditions of the attribution pass rule and the verdict.

    Both against ``baseline``, the input touches scored on the same clips: attribution
    accuracy at least ``rule.min_gain`` higher, first contacts with the right player
    not fewer.
    """
    r = rule.radius
    acc = _ratio(c.n_attr_right.get(r, 0), c.n_attr_scored.get(r, 0))
    base = _ratio(baseline.n_attr_right.get(r, 0), baseline.n_attr_scored.get(r, 0))
    first = c.n_attr_right_by_event.get(r, {}).get("first_contact", 0)
    base_first = baseline.n_attr_right_by_event.get(r, {}).get("first_contact", 0)
    ok_acc, ok_first = bool(acc >= base + rule.min_gain), first >= base_first
    verdict = "met" if ok_acc and ok_first else "NOT met"
    return (
        f"pass rule +-{r}: attribution {100 * acc:.1f}% "
        f"(>= {100 * (base + rule.min_gain):.1f}%: {'yes' if ok_acc else 'no'}), "
        f"first contact right {first} (>= {base_first}: {'yes' if ok_first else 'no'}) "
        f"-> {verdict}"
    )
