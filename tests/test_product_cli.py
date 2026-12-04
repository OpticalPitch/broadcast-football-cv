"""``bfcv``, the product command: config kinds, the workspace, loud failures."""

from pathlib import Path

import pytest
import yaml

from bfcv import cli
from bfcv.team_review import TeamReviewConfig
from bfcv.workspace import CONFIG_DIR_ENV, WORKSPACE_ENV, config_path, workspace_root

REPO = Path(__file__).resolve().parents[1]
REVIEW = "pilot_review_118578_club"
REPORT = "pilot_118578_club"


def _review_raw() -> dict:
    return yaml.safe_load((REPO / "configs" / f"{REVIEW}.yaml").read_text())


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty workspace with a configs folder, outside the source tree."""
    (tmp_path / "configs").mkdir()
    monkeypatch.setenv(WORKSPACE_ENV, str(tmp_path))
    monkeypatch.delenv(CONFIG_DIR_ENV, raising=False)
    return tmp_path


def _write(workspace: Path, name: str, raw: object) -> Path:
    path = workspace / "configs" / f"{name}.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


def test_every_product_config_in_the_repo_parses() -> None:
    kinds = {}
    for path in sorted((REPO / "configs").glob("*.yaml")):
        raw = yaml.safe_load(path.read_text())
        try:
            kind = cli.config_kind("run", path.stem, raw)
        except cli.ConfigError:
            continue
        cli.parse_config(kind, path.stem, raw)
        kinds[path.stem] = kind
    assert kinds[REVIEW] == "team_review" and kinds[REPORT] == "pilot_report"
    assert sum(k == "team_review" for k in kinds.values()) == 9


@pytest.mark.parametrize("research", ["thesis_baseline", "st2_pipeline_t2", "st2_positions"])
def test_a_research_config_is_refused_by_name(
    research: str, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(WORKSPACE_ENV, str(REPO))
    assert cli.main(["run", research]) == 1
    err = capsys.readouterr().err
    assert "bfcv-research" in err and "team_review" in err


def test_an_unknown_kind_is_an_error_not_a_research_parse(
    workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write(workspace, "typo", {"team_reveiw": {"match": "1"}})
    assert cli.main(["run", "typo"]) == 1
    err = capsys.readouterr().err
    assert "typo" in err and "team_reveiw" in err and "expected one of" in err


def test_a_config_that_is_not_a_mapping_is_an_error(
    workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write(workspace, "list", [1, 2])
    assert cli.main(["run", "list"]) == 1
    assert "not a YAML mapping" in capsys.readouterr().err


def test_two_kinds_in_one_config_is_an_error() -> None:
    with pytest.raises(cli.ConfigError, match="more than one kind"):
        cli.config_kind("run", "x", {"team_review": {}, "pilot_report": {}})


def test_each_command_takes_its_own_kinds(workspace: Path, capsys) -> None:
    _write(workspace, "report", {"pilot_report": {}})
    assert cli.main(["teams", "report"]) == 1
    assert "expected one of ['team_review']" in capsys.readouterr().err
    assert cli.main(["eval", "report"]) == 1


def test_a_missing_config_is_an_error(workspace: Path, capsys) -> None:
    assert cli.main(["run", "nope"]) == 1
    assert "config not found" in capsys.readouterr().err


@pytest.mark.parametrize("key", ["pipeline_config", "team_config"])
def test_the_old_research_config_keys_fail_loudly(key: str) -> None:
    raw = _review_raw()
    raw["team_review"][key] = "configs/thesis_baseline.yaml"
    with pytest.raises(ValueError, match=f"team_review.{key} is no longer read"):
        TeamReviewConfig.from_dict(REVIEW, raw)


def test_an_unknown_review_key_fails_loudly(workspace: Path, capsys) -> None:
    raw = _review_raw()
    raw["team_review"]["tiels"] = {}
    _write(workspace, "review", raw)
    assert cli.main(["run", "review"]) == 1
    assert "unknown keys ['tiels']" in capsys.readouterr().err


def test_an_unknown_detector_key_fails_loudly() -> None:
    raw = _review_raw()
    raw["team_review"]["detector"]["confidence"] = 0.3
    with pytest.raises(ValueError, match="detector: unknown keys"):
        TeamReviewConfig.from_dict(REVIEW, raw)


def test_the_review_team_stage_needs_two_clusters() -> None:
    raw = _review_raw()
    raw["team_review"]["team"]["kmeans"]["n_clusters"] = 3
    with pytest.raises(ValueError, match="n_clusters must be 2"):
        TeamReviewConfig.from_dict(REVIEW, raw)


def test_product_weights_must_be_pinned() -> None:
    raw = _review_raw()
    del raw["team_review"]["detector"]["weights"]["sha256"]
    with pytest.raises(ValueError, match="sha256"):
        TeamReviewConfig.from_dict(REVIEW, raw)


def test_render_reads_the_report_under_the_workspace(workspace: Path, capsys) -> None:
    raw = yaml.safe_load((REPO / "configs" / f"{REPORT}.yaml").read_text())
    raw["pilot_report"]["out_dir"] = "outputs/report"
    _write(workspace, "report", raw)
    assert cli.main(["render", "report"]) == 1  # nothing run yet
    err = capsys.readouterr().err
    assert str(workspace / "outputs" / "report" / "report_doc.json") in err


def test_a_config_can_be_given_as_a_path(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setenv(WORKSPACE_ENV, str(tmp_path))
    path = tmp_path / "elsewhere" / "mine.yaml"
    path.parent.mkdir()
    path.write_text(yaml.safe_dump({"other": 1}))
    assert cli.main(["run", str(path)]) == 1
    assert "mine is not a config" in capsys.readouterr().err


def test_the_workspace_comes_from_the_environment(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv(WORKSPACE_ENV, str(tmp_path))
    assert workspace_root() == tmp_path.resolve()
    monkeypatch.delenv(WORKSPACE_ENV)
    monkeypatch.chdir(tmp_path)
    assert workspace_root() == tmp_path.resolve()


def test_a_missing_workspace_is_an_error(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setenv(WORKSPACE_ENV, str(tmp_path / "missing"))
    with pytest.raises(RuntimeError, match=WORKSPACE_ENV):
        workspace_root()
    assert cli.main(["run", REVIEW]) == 1
    assert WORKSPACE_ENV in capsys.readouterr().err


def test_configs_resolve_in_the_config_dir(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    assert config_path("x", root, {}) == root / "configs" / "x.yaml"
    assert (
        config_path("x", root, {CONFIG_DIR_ENV: str(tmp_path / "c")}) == tmp_path / "c" / "x.yaml"
    )
    assert config_path("a/b.yml", root, {}) == Path("a/b.yml")


def test_no_source_tree_path_is_left_in_the_product() -> None:
    for module in ("cli", "pilot_runs", "workspace", "player_detector", "team_review"):
        source = (REPO / "src" / "bfcv" / f"{module}.py").read_text(encoding="utf8")
        assert "REPO_ROOT" not in source and "parents[2]" not in source, module
