"""A6, R2: the detector round on a small synthetic dataset, with scripted detectors."""

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml

from bfcv import research_cli as cli
from bfcv.dataset import (
    ANNOTATIONS_FILE,
    BOX_COLUMNS,
    FRAME_COLUMNS,
    SPLITS,
    coco_dict,
    dataset_checksum,
    frames_checksum,
    image_name,
)
from bfcv.eval.detection import Counts
from bfcv.eval.detector_round import (
    BALL,
    BALL_TILES,
    LINES,
    PERSON,
    PRED_COLUMNS,
    DetectorRoundConfig,
    RoundRefused,
    check_dataset,
    choose_thresholds,
    f1,
    load_truth,
    pass_rows_set1,
    pass_rows_set2,
    set1_metrics,
)
from bfcv.eval.results import RESULT_COLUMNS, Revision
from bfcv.interfaces import Detections

REPO_ROOT = Path(__file__).resolve().parents[1]
A6_DATASET_SHA256 = "bedd170e48807fdb6f1ba21967336043fe82ef31de53e905ad3e27d7462ed1f7"
SHA = "fedcba9876543210fedcba9876543210fedcba98"
CLASSES = ("player", "goalkeeper", "referee", "ball")

# The same scene on every frame, 160 by 96 px.
P1 = (10.0, 20.0, 20.0, 50.0)
P2 = (60.0, 20.0, 70.0, 50.0)
KEEPER = (120.0, 20.0, 130.0, 50.0)
REFEREE = (100.0, 30.0, 108.0, 55.0)
BALL_BOX = (80.0, 40.0, 84.0, 44.0)  # 4 px: the smallest size bin
COACH = (40.0, 0.0, 50.0, 8.0)  # on the bench, unlabelled, inside the ignore region
BENCH = (0.0, 0.0, 160.0, 10.0)
NOWHERE = (140.0, 60.0, 150.0, 90.0)  # a false box on the pitch
LABELS = [
    ("player", P1),
    ("player", P2),
    ("goalkeeper", KEEPER),
    ("referee", REFEREE),
    ("ball", BALL_BOX),
]
MATCHES = [
    ("train", "wyscout/m1", 1),
    ("valid", "wyscout/mv", 2),
    ("test", "wyscout/mt1", 2),
    ("test", "wyscout/mt2", 2),
]


class Scripted:
    """The same ``(class id, box, score)`` boxes on every frame."""

    def __init__(self, boxes: list[tuple[int, tuple[float, ...], float]]) -> None:
        self._boxes = boxes

    def detect(self, image: np.ndarray, frame_idx: int) -> Detections:
        n = len(self._boxes)
        return Detections(
            frame_idx=np.full(n, frame_idx, dtype=np.int64),
            bbox_xyxy_px=np.array([b for _, b, _ in self._boxes], dtype=np.float64).reshape(n, 4),
            score=np.array([s for _, _, s in self._boxes], dtype=np.float64),
            class_id=np.array([c for c, _, _ in self._boxes], dtype=np.int64),
        )


# Detector class ids as the config of the repo names them per system.
SCRIPTS: dict[str, dict[str, list[tuple[int, tuple[float, ...], float]]]] = {
    # Soccana: no goalkeeper class, and it finds the coach, with its best score.
    "S0": {
        PERSON: [(0, COACH, 0.95), (0, P1, 0.9), (0, P2, 0.8), (0, KEEPER, 0.7), (2, REFEREE, 0.6)],
        BALL: [(1, BALL_BOX, 0.9)],
    },
    # COCO weights: one person class, a false box at 0.3 and a false ball at 0.2.
    "S1": {
        PERSON: [
            (1, P1, 0.9),
            (1, P2, 0.8),
            (1, KEEPER, 0.7),
            (1, REFEREE, 0.6),
            (1, NOWHERE, 0.3),
        ],
        BALL: [(37, BALL_BOX, 0.4), (37, (30.0, 70.0, 34.0, 74.0), 0.2)],
    },
    # Fine-tuned: all four classes, in its 0-based ids, but it misses the second player.
    "S2": {
        PERSON: [(0, P1, 0.9), (1, KEEPER, 0.7), (2, REFEREE, 0.6)],
        BALL: [(3, BALL_BOX, 0.9)],
    },
}


def _dataset(repo: Path) -> str:
    """Write a checked, frozen dataset under ``out/ds`` and return its checksum."""
    root = repo / "out" / "ds"
    rows = []
    for split, match, n in MATCHES:
        for i in range(n):
            name = image_name(match, "a.mp4", i + 1)
            path = root / split / name
            path.parent.mkdir(parents=True, exist_ok=True)
            assert cv2.imwrite(str(path), np.full((96, 160, 3), 60 + 20 * i, dtype=np.uint8))
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            rows.append((split, match, "a.mp4", 1, i + 1, name, 160, 96, sha))
    frames = pd.DataFrame(rows, columns=FRAME_COLUMNS)
    frames.to_parquet(root / "frames.parquet", index=False)
    labels_sha, ignore_sha = {}, {}
    for split in SPLITS:
        part = frames[frames["split"] == split]
        boxes = pd.DataFrame(
            [(split, image, name, *box) for image in part["image"] for name, box in LABELS],
            columns=BOX_COLUMNS,
        )
        text = json.dumps(coco_dict(part, boxes, CLASSES))
        (root / split / ANNOTATIONS_FILE).write_text(text)
        labels_sha[split] = hashlib.sha256(text.encode()).hexdigest()
        if split != "train":
            regions = pd.DataFrame(
                [(split, image, "ignore", *BENCH) for image in part["image"]], columns=BOX_COLUMNS
            )
            text = json.dumps(coco_dict(part, regions, ["ignore"]))
            (root / "ignore").mkdir(exist_ok=True)
            (root / "ignore" / f"{split}.json").write_text(text)
            ignore_sha[split] = hashlib.sha256(text.encode()).hexdigest()
    manifest = {
        "frames_sha256": frames_checksum(frames),
        "labels_sha256": labels_sha,
        "ignore_sha256": ignore_sha,
        "split_frozen": True,
    }
    manifest["dataset_sha256"] = dataset_checksum(manifest["frames_sha256"], labels_sha, ignore_sha)
    (root / "manifest.json").write_text(json.dumps(manifest))
    return manifest["dataset_sha256"]


def _raw(dataset_sha256: str | None = None) -> dict[str, Any]:
    """The round config of the repo, pointed at the synthetic dataset."""
    raw = yaml.safe_load((REPO_ROOT / "configs" / "detector_round_r2.yaml").read_text())
    section = raw["detector_round"]
    section["dataset"], section["out_dir"], section["results_dir"] = "out/ds", "out/r2", "out/eval"
    section["dataset_sha256"] = dataset_sha256
    # The repo names the real set 2 tables; the synthetic repo has none until a test writes them.
    section["set2"]["results"] = {name: None for name in section["set2"]["results"]}
    return raw


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(cli, "WORKSPACE", tmp_path)
    monkeypatch.setattr(cli, "git_revision", lambda _: Revision(SHA, dirty=False))
    monkeypatch.setattr(cli, "machine_id", lambda: "M")

    def detectors(system: Any, cfg: Any, device: str) -> dict[str, Scripted]:
        script = SCRIPTS[system.name]
        return {
            PERSON: Scripted(script[PERSON]),
            BALL: Scripted(script[BALL]),
            BALL_TILES: Scripted(script[BALL]),
        }

    monkeypatch.setattr(cli, "_round_detectors", detectors)
    return tmp_path


def test_the_round_config_of_the_repo_is_the_fixed_round() -> None:
    raw = yaml.safe_load((REPO_ROOT / "configs" / "detector_round_r2.yaml").read_text())
    cfg = DetectorRoundConfig.from_dict("detector_round_r2", raw)
    assert cfg.dataset == Path("outputs/detector_dataset_s2")
    # Pinned 2026-11-22 after valid and test were corrected (plan, A6, PR 3).
    assert cfg.dataset_sha256 == A6_DATASET_SHA256
    assert (cfg.val_split, cfg.test_split) == ("valid", "test")
    assert [s.name for s in cfg.systems] == ["S0", "S1", "S2"]
    assert (cfg.baseline, cfg.judged) == ("S0", "S2")
    # The bounds the owner fixed on 2026-11-16.
    rule, set2 = cfg.pass_rule, cfg.set2
    assert (rule.player_recall_max_drop, rule.person_ap50_max_drop) == (1.0, 1.0)
    assert rule.ball_recall_max_drop == 3.0
    assert (set2.clip_mae_max_rise, set2.pc_in_box_bias_max_rise) == (0.02, 0.02)
    assert set2.autonomous_max_drop == 2
    # Named after the set 2 runs at ca70702 (2026-11-23).
    assert {k: None if v is None else str(v) for k, v in set2.results.items()} == {
        "S0": "outputs/eval/a2_team_colour__ca7070253f0c.parquet",
        "S1": "outputs/eval/l1_rfdetr_medium_1120__ca7070253f0c.parquet",
        "S2": "outputs/eval/l1_rfdetr_medium_a6__ca7070253f0c.parquet",
    }
    assert cfg.ball_radius_diameters == 1.0 and cfg.ball_size_bins_px == (8, 12, 20)
    assert cfg.match_iou == 0.5 and cfg.ignore_min_share == 0.5
    # S0 runs at the pipeline's thresholds; S1 and S2 get theirs on the val match.
    assert cfg.system("S0").thresholds == {PERSON: 0.25, BALL: 0.25, BALL_TILES: 0.25}
    assert cfg.system("S1").thresholds is None and cfg.system("S2").thresholds is None
    assert cfg.system("S0").ids(PERSON, "ball") == (0, 2)
    assert cfg.system("S2").ids(BALL_TILES, "ball") == (3,)
    # Owner decision of 2026-11-22, the same value as pipeline_rfdetr_s2.
    assert cfg.system("S2").settings["agnostic_nms_iou"] == 0.7
    # The 1120 px run taken at PR 5 (2026-11-23): S2 pinned, S1 at its resolution.
    s2 = cfg.system("S2").settings
    assert s2["weights"]["file"] == "a6_train_rfdetr_medium_1120.pth"
    assert s2["weights"]["sha256"] == (
        "b2cac9dde995d35d28eec432bf0e826b4b64886fb298af30c1a6be3281f9937b"
    )
    assert s2["resolution"] == cfg.system("S1").settings["resolution"] == 1120
    assert cfg.system("S1").person_classes("ball") == {"person"}
    grid = cfg.grid()
    assert (grid[0], grid[-1], len(grid)) == (0.05, 0.95, 91)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda s: s.update(test_split="valid"), "not chosen on the test split"),
        (lambda s: s["thresholds"]["grid"].update(lo=0.001), "score_floor <= lo"),
        (lambda s: s.update(judged="S9"), "S9 is not one of the systems"),
        (lambda s: s["systems"]["S1"].update(backend="yolo"), "backend is one of"),
        (lambda s: s["systems"]["S1"].update(class_names={1: "coach", 37: "ball"}), "class_names"),
        (lambda s: s["systems"]["S1"].update(class_names={1: "person"}), "class_names"),
        (lambda s: s["systems"]["S0"]["thresholds"].pop("ball_tiles"), "thresholds for"),
        (lambda s: s["systems"]["S0"]["thresholds"].update(ball=0.001), "under score_floor"),
        (lambda s: s["set2"]["results"].update(S7=None), "set2.results names a system"),
        (lambda s: s["ball"].update(size_bins_px=[12, 8]), "must ascend"),
    ],
)
def test_the_config_is_checked(change: Any, message: str) -> None:
    raw = _raw()
    change(raw["detector_round"])
    with pytest.raises(ValueError, match=message):
        DetectorRoundConfig.from_dict("r2", raw)


def test_f1_of_counts() -> None:
    assert f1(Counts(tp=2, fp=1, fn=1)) == pytest.approx(2 / 3)
    assert f1(Counts(tp=0, fp=0, fn=0)) == 0.0 and f1(Counts(tp=0, fp=3, fn=2)) == 0.0


def test_the_round_refuses_a_dataset_that_is_not_the_pinned_one(tmp_path: Path) -> None:
    sha = _dataset(tmp_path)
    with pytest.raises(RoundRefused, match=f"not pinned in the config.*{sha}"):
        check_dataset(DetectorRoundConfig.from_dict("r2", _raw()), tmp_path)
    with pytest.raises(RoundRefused, match="another dataset than the config pins"):
        check_dataset(DetectorRoundConfig.from_dict("r2", _raw("0" * 64)), tmp_path)
    cfg = DetectorRoundConfig.from_dict("r2", _raw(sha))
    assert check_dataset(cfg, tmp_path)["dataset_sha256"] == sha

    root = tmp_path / "out" / "ds"
    regions = root / "ignore" / "test.json"
    kept = regions.read_text()
    regions.write_text(kept.replace("160.0", "150.0"))
    with pytest.raises(RoundRefused, match="test.json is missing or differs"):
        check_dataset(cfg, tmp_path)
    regions.write_text(kept)
    manifest = json.loads((root / "manifest.json").read_text())
    (root / "manifest.json").write_text(json.dumps(manifest | {"split_frozen": False}))
    with pytest.raises(RoundRefused, match="not frozen"):
        check_dataset(cfg, tmp_path)
    (root / "manifest.json").write_text(json.dumps(manifest | {"dataset_sha256": None}))
    with pytest.raises(RoundRefused, match="not every split"):
        check_dataset(cfg, tmp_path)


def _boxes(truth: Any, script: dict[str, list], names: dict[int, str]) -> pd.DataFrame:
    rows = [
        [f.split, f.image, line, names[c], score, *box]
        for f in truth.frames.itertuples(index=False)
        for line in LINES
        for c, box, score in script[BALL if line == BALL_TILES else line]
    ]
    return pd.DataFrame(rows, columns=PRED_COLUMNS)


def test_thresholds_are_the_best_f1_on_val_and_the_lowest_of_a_tie(tmp_path: Path) -> None:
    sha = _dataset(tmp_path)
    cfg = DetectorRoundConfig.from_dict("r2", _raw(sha))
    truth = load_truth(cfg, tmp_path, check_dataset(cfg, tmp_path))
    assert set(truth.frames["split"]) == {"valid", "test"} and len(truth.frames) == 6
    assert len(truth.labels) == 6 * 5 and len(truth.regions) == 6
    val = truth.of(list(truth.frames["image"][truth.frames["split"] == "valid"]))

    s1 = cfg.system("S1")
    chosen = choose_thresholds(cfg, s1, val, _boxes(truth, SCRIPTS["S1"], s1.class_names))
    # Over the false box at 0.3 and the false ball at 0.2, and no higher than needed.
    assert chosen[PERSON] == {"threshold": 0.31, "f1_val": 1.0, "fixed": 0.0}
    assert chosen[BALL]["threshold"] == 0.21 and chosen[BALL_TILES]["threshold"] == 0.21

    s0 = cfg.system("S0")
    fixed = choose_thresholds(cfg, s0, val, _boxes(truth, SCRIPTS["S0"], s0.class_names))
    assert {line: v["threshold"] for line, v in fixed.items()} == s0.thresholds
    # The coach on the bench is in an ignore region: no false box, F1 of 1.
    assert fixed[PERSON]["f1_val"] == 1.0 and fixed[PERSON]["fixed"] == 1.0


def test_set_1_scores_each_system_on_the_classes_it_has(tmp_path: Path) -> None:
    sha = _dataset(tmp_path)
    cfg = DetectorRoundConfig.from_dict("r2", _raw(sha))
    truth = load_truth(cfg, tmp_path, check_dataset(cfg, tmp_path))
    test = truth.of(list(truth.frames["image"][truth.frames["split"] == "test"]))
    at = {PERSON: 0.25, BALL: 0.25, BALL_TILES: 0.25}

    def numbers(name: str) -> dict[str, float]:
        system = cfg.system(name)
        pred = _boxes(test, SCRIPTS[name], system.class_names)
        return set1_metrics(cfg, system, test, pred, at)

    s0, s1, s2 = numbers("S0"), numbers("S1"), numbers("S2")
    assert (s0["n_frames"], s0["n_person"], s0["n_players"], s0["n_ball"]) == (4, 16, 12, 4)
    # S0: everyone found, the coach left out, players scored with the goalkeepers.
    assert s0["player_recall"] == 1.0 and s0["ap50_person"] == pytest.approx(1.0)
    assert s0["person_precision"] == 1.0 and s0["ap50_player_goalkeeper"] == pytest.approx(1.0)
    assert s0["ap50_referee"] == pytest.approx(1.0)
    assert "ap50_player" not in s0 and "ap50_goalkeeper" not in s0
    # S1: one person class, no line per class; the false box costs precision at 0.25.
    assert not {"ap50_player", "ap50_goalkeeper", "ap50_referee", "ap50_player_goalkeeper"} & set(
        s1
    )
    assert s1["player_recall"] == 1.0 and s1["person_precision"] == pytest.approx(16 / 20)
    assert s1["ball_precision"] == 1.0  # the false ball is under 0.25
    # S2: one of two players missed.
    assert s2["player_recall"] == pytest.approx(2 / 3) and s2["person_recall"] == 0.75
    assert s2["ap50_person"] == pytest.approx(76 / 101)
    assert s2["ap50_goalkeeper"] == pytest.approx(1.0) and s2["ap50_referee"] == pytest.approx(1.0)
    assert s2["ap50_player"] == pytest.approx(51 / 101)
    assert s2["ap50_player_goalkeeper"] == pytest.approx(67 / 101)
    for found in (s0, s1, s2):
        assert found["ball_recall"] == 1.0 and found["ball_tiles_recall"] == 1.0
        assert found["ball_recall_<8px"] == 1.0 and found["n_ball_<8px"] == 4
        assert np.isnan(found["ball_recall_>=20px"]) and found["n_ball_>=20px"] == 0
        assert found["ball_recall_iou"] == 1.0 and found["ap50_ball"] == pytest.approx(1.0)


def _set1(values: dict[str, tuple[float, float, float]]) -> list[dict[str, Any]]:
    metrics = ("player_recall", "ap50_person", "ball_recall")
    return [
        {"check": "set1", "variant": f"{system}/{scope}", "metric": m, "value": v}
        for system, numbers in values.items()
        for scope in ("pooled", "wyscout/mt1")
        for m, v in zip(metrics, numbers, strict=True)
    ]


def test_the_pass_rule_of_set_1_is_in_points_and_needs_every_line() -> None:
    cfg = DetectorRoundConfig.from_dict("r2", _raw())
    rows = pass_rows_set1(cfg, _set1({"S0": (0.95, 0.90, 0.60), "S2": (0.94, 0.905, 0.57)}))
    by = {r["metric"]: r["value"] for r in rows}
    assert {(r["check"], r["variant"]) for r in rows} == {("pass_rule", "set1")}
    assert by["player_recall_worse_by"] == pytest.approx(1.0) and by["player_recall_met"] == 1.0
    assert by["ap50_person_worse_by"] == pytest.approx(-0.5) and by["ap50_person_met"] == 1.0
    assert by["ball_recall_worse_by"] == pytest.approx(3.0) and by["ball_recall_bound"] == 3.0
    assert by["met"] == 1.0 and rows[-1]["metric"] == "met"

    worse = pass_rows_set1(cfg, _set1({"S0": (0.95, 0.90, 0.60), "S2": (0.95, 0.90, 0.56)}))
    by = {r["metric"]: r["value"] for r in worse}
    assert by["ball_recall_met"] == 0.0 and by["player_recall_met"] == 1.0 and by["met"] == 0.0
    # A number that is missing is not met.
    missing = pass_rows_set1(cfg, _set1({"S0": (0.95, 0.90, 0.60), "S2": (0.95, 0.90, np.nan)}))
    assert {r["metric"]: r["value"] for r in missing}["met"] == 0.0


def _pipeline_results(
    path: Path,
    mae: float,
    bias: float,
    autonomous: int,
    machine: str | None = "M",
    num_threads: int | None = 8,
) -> None:
    rows = [
        ("clip_mae", "pipeline", "pc_mean", mae),
        ("clip_mae", "pipeline", "pc_in_box", mae + 0.05),
        ("clip_mae", "gt_teams", "pc_mean", 9.0),  # another variant, not read
        ("pc_in_box_bias", "pipeline", "pc_in_box", bias),
        ("ball_coverage", "pipeline", "n_autonomous", float(autonomous)),
    ]
    table = pd.DataFrame(rows, columns=["check", "variant", "metric", "value"])
    table.insert(0, "config", "c")
    table.insert(1, "commit", SHA)
    table.insert(2, "dirty", False)
    table.insert(3, "machine", machine)
    table.insert(4, "num_threads", num_threads)
    path.parent.mkdir(parents=True, exist_ok=True)
    table[RESULT_COLUMNS].to_parquet(path, index=False)


def test_the_pass_rule_of_set_2_reads_the_pipeline_tables(tmp_path: Path) -> None:
    raw = _raw()
    assert pass_rows_set2(DetectorRoundConfig.from_dict("r2", raw), tmp_path) is None
    raw["detector_round"]["set2"]["results"] = {"S0": "out/eval/s0.parquet", "S1": None, "S2": "x"}
    cfg = DetectorRoundConfig.from_dict("r2", raw)
    _pipeline_results(tmp_path / "out/eval/s0.parquet", mae=0.10, bias=-0.14, autonomous=28)
    with pytest.raises(RoundRefused, match="x does not exist"):
        pass_rows_set2(cfg, tmp_path)

    raw["detector_round"]["set2"]["results"]["S2"] = "out/eval/s2.parquet"
    cfg = DetectorRoundConfig.from_dict("r2", raw)
    _pipeline_results(tmp_path / "out/eval/s2.parquet", mae=0.12, bias=0.15, autonomous=26)
    by = {r["metric"]: r["value"] for r in pass_rows_set2(cfg, tmp_path)}
    assert (
        by["clip_mae_pc_mean_worse_by"] == pytest.approx(0.02) and by["clip_mae_pc_mean_met"] == 1
    )
    assert by["clip_mae_pc_in_box_met"] == 1.0
    # The bias is judged by its size, whatever its sign.
    assert by["pc_in_box_bias_abs_worse_by"] == pytest.approx(0.01)
    assert by["n_autonomous_worse_by"] == 2.0 and by["n_autonomous_met"] == 1.0 and by["met"] == 1.0

    _pipeline_results(tmp_path / "out/eval/s2.parquet", mae=0.121, bias=0.15, autonomous=25)
    by = {r["metric"]: r["value"] for r in pass_rows_set2(cfg, tmp_path)}
    assert by["clip_mae_pc_mean_met"] == 0.0 and by["n_autonomous_met"] == 0.0 and by["met"] == 0.0
    table = pd.read_parquet(tmp_path / "out/eval/s2.parquet")
    table[table["check"] != "ball_coverage"].to_parquet(tmp_path / "out/eval/s2.parquet")
    with pytest.raises(RoundRefused, match="a table lacks"):
        pass_rows_set2(cfg, tmp_path)


def test_run_and_eval_of_a_round_end_to_end(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    raw = _raw(_dataset(repo))
    assert cli._run_detector_round("r2", raw) == 0
    out = repo / "out" / "r2"
    boxes = pd.read_parquet(out / "predictions" / "S2.parquet")
    assert list(boxes.columns) == PRED_COLUMNS and set(boxes["split"]) == {"valid", "test"}
    assert len(boxes) == 6 * (3 + 1 + 1) and set(boxes["line"]) == set(LINES)
    assert set(boxes["class"]) == {"player", "goalkeeper", "referee", "ball"}
    card = json.loads((out / "predictions" / "S2.json").read_text())
    assert (
        card["commit"] == SHA and card["dataset_sha256"] == raw["detector_round"]["dataset_sha256"]
    )
    # A second run makes no box again.
    capsys.readouterr()
    assert cli._run_detector_round("r2", raw) == 0
    assert capsys.readouterr().out.count("boxes kept") == 3

    assert cli._eval_detector_round("r2", raw) == 0
    printed = capsys.readouterr().out
    thresholds = json.loads((out / "thresholds.json").read_text())
    assert thresholds["S0"][PERSON] == {"threshold": 0.25, "f1_val": 1.0, "fixed": 1.0}
    assert (
        thresholds["S1"][PERSON]["threshold"] == 0.31
        and thresholds["S1"][BALL]["threshold"] == 0.21
    )
    assert thresholds["S2"][PERSON]["threshold"] == 0.05  # every threshold up to 0.6 ties

    results = pd.read_parquet(repo / "out" / "eval" / f"r2__{SHA[:12]}.parquet")
    value = results.set_index(["check", "variant", "metric"])["value"]
    assert value[("set1", "S0/pooled", "player_recall")] == 1.0
    assert value[("set1", "S2/pooled", "player_recall")] == pytest.approx(2 / 3)
    assert value[("set1", "S2/wyscout/mt1", "n_frames")] == 2
    assert value[("set1", "S2/wyscout/mt2", "player_recall")] == pytest.approx(2 / 3)
    assert value[("set1", "S1/pooled", "person_precision")] == 1.0  # at its own threshold
    assert value[("thresholds", "S1", "person_threshold")] == 0.31
    assert value[("pass_rule", "set1", "player_recall_worse_by")] == pytest.approx(100 / 3)
    assert value[("pass_rule", "set1", "player_recall_met")] == 0.0
    assert value[("pass_rule", "set1", "ball_recall_met")] == 1.0
    assert value[("pass_rule", "set1", "met")] == 0.0
    assert ("pass_rule", "round", "met") not in value.index
    assert "set 1: player_recall worse by 33.333, bound 1: NOT met" in printed
    assert "set 2: not run" in printed and "round: open until set 2 has run" in printed

    # With the two pipeline tables named, set 2 and the round are judged too.
    _pipeline_results(repo / "out/eval/s0.parquet", mae=0.10, bias=0.14, autonomous=28)
    _pipeline_results(repo / "out/eval/s2.parquet", mae=0.10, bias=0.14, autonomous=28)
    named = copy.deepcopy(raw)
    named["detector_round"]["set2"]["results"] |= {
        "S0": "out/eval/s0.parquet",
        "S2": "out/eval/s2.parquet",
    }
    assert cli._eval_detector_round("r2", named) == 0
    printed = capsys.readouterr().out
    results = pd.read_parquet(repo / "out" / "eval" / f"r2__{SHA[:12]}.parquet")
    value = results.set_index(["check", "variant", "metric"])["value"]
    assert (
        value[("pass_rule", "set2", "met")] == 1.0 and value[("pass_rule", "round", "met")] == 0.0
    )
    assert "set 2: met" in printed and "round: NOT met" in printed


def test_the_test_split_is_scored_with_every_system_at_once(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raw = _raw(_dataset(repo))
    assert cli._run_detector_round("r2", raw) == 0
    (repo / "out" / "r2" / "predictions" / "S2.parquet").unlink()
    capsys.readouterr()
    assert cli._eval_detector_round("r2", raw) == 1
    assert "no boxes of S2" in capsys.readouterr().err
    assert not (repo / "out" / "eval").exists()


def test_boxes_made_under_other_settings_are_not_scored(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raw = _raw(_dataset(repo))
    assert cli._run_detector_round("r2", raw) == 0
    changed = copy.deepcopy(raw)
    changed["detector_round"]["systems"]["S1"]["resolution"] = 1280
    capsys.readouterr()
    assert cli._eval_detector_round("r2", changed) == 1
    assert "boxes of S1 were made on another dataset or under other settings" in (
        capsys.readouterr().err
    )
    assert cli._run_detector_round("r2", changed) == 1
    assert "Give the changed config another out_dir" in capsys.readouterr().err
    # The thresholds and the pass rule are no setting of the boxes.
    eased = copy.deepcopy(raw)
    eased["detector_round"]["pass_rule"]["player_recall_max_drop"] = 50.0
    eased["detector_round"]["systems"]["S0"]["thresholds"]["person"] = 0.5
    assert cli._eval_detector_round("r2", eased) == 0


def test_a_round_stops_on_a_changed_frame_or_an_unpinned_dataset(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sha = _dataset(repo)
    assert cli._run_detector_round("r2", _raw()) == 1
    assert f"the dataset at out/ds has {sha}" in capsys.readouterr().err
    frames = pd.read_parquet(repo / "out" / "ds" / "frames.parquet")
    victim = frames[frames["split"] == "test"].iloc[0]
    path = repo / "out" / "ds" / "test" / victim["image"]
    path.write_bytes(path.read_bytes() + b"x")
    assert cli._run_detector_round("r2", _raw(sha)) == 1
    assert "differs from the frame list" in capsys.readouterr().err
    assert not (repo / "out" / "r2" / "predictions" / "S0.parquet").exists()

    data = _raw(sha)
    data["detector_round"]["out_dir"] = "data/r2"
    assert cli._run_detector_round("r2", data) == 1
    assert "writes nothing under data/" in capsys.readouterr().err


def test_set_2_must_come_from_the_machine_threads_and_commit_of_set_1(tmp_path: Path) -> None:
    raw = _raw()
    raw["detector_round"]["set2"]["results"] |= {"S0": "e/s0.parquet", "S2": "e/s2.parquet"}
    cfg = DetectorRoundConfig.from_dict("r2", raw)
    assert cfg.num_threads == 8  # detector_round_r2 pins it
    made = {"commit": SHA, "machine": "M", "num_threads": 8}
    _pipeline_results(tmp_path / "e/s0.parquet", mae=0.1, bias=0.1, autonomous=28)
    _pipeline_results(tmp_path / "e/s2.parquet", mae=0.1, bias=0.1, autonomous=28)
    assert pass_rows_set2(cfg, tmp_path, made) is not None

    _pipeline_results(tmp_path / "e/s2.parquet", mae=0.1, bias=0.1, autonomous=28, num_threads=7)
    with pytest.raises(RoundRefused, match="s2.parquet has num_threads"):
        pass_rows_set2(cfg, tmp_path, made)
    _pipeline_results(tmp_path / "e/s2.parquet", mae=0.1, bias=0.1, autonomous=28, machine="X")
    with pytest.raises(RoundRefused, match="s2.parquet has machine"):
        pass_rows_set2(cfg, tmp_path, made)
    with pytest.raises(RoundRefused, match="has commit"):
        pass_rows_set2(cfg, tmp_path, made | {"commit": "f" * 40})
    # A library-default run matches a null thread count.
    _pipeline_results(tmp_path / "e/s0.parquet", mae=0.1, bias=0.1, autonomous=28, num_threads=None)
    _pipeline_results(tmp_path / "e/s2.parquet", mae=0.1, bias=0.1, autonomous=28, num_threads=None)
    assert pass_rows_set2(cfg, tmp_path, made | {"num_threads": None}) is not None
    # A table from before the columns existed is refused.
    table = pd.read_parquet(tmp_path / "e/s2.parquet").drop(columns=["machine", "num_threads"])
    table.to_parquet(tmp_path / "e/s2.parquet", index=False)
    with pytest.raises(RoundRefused, match="not recorded"):
        pass_rows_set2(cfg, tmp_path, made | {"num_threads": None})


def test_eval_refuses_boxes_from_two_commits_or_another_thread_count(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raw = _raw(_dataset(repo))
    assert cli._run_detector_round("r2", raw) == 0
    card_path = repo / "out" / "r2" / "predictions" / "S1.json"
    card = json.loads(card_path.read_text())
    assert card["machine"] == "M" and card["num_threads"] == 8
    card_path.write_text(json.dumps(card | {"commit": "f" * 40}))
    capsys.readouterr()
    assert cli._eval_detector_round("r2", raw) == 1
    assert "more than one commit" in capsys.readouterr().err

    card_path.write_text(json.dumps(card | {"num_threads": 7}))
    assert cli._eval_detector_round("r2", raw) == 1
    assert "under other settings" in capsys.readouterr().err
