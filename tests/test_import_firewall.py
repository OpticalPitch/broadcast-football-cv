"""The licence firewall (CLAUDE.md, audit 2026-12-02 C1 and C2, docs/decisions.md D2): the
set-piece application never imports research code or AGPL packages, the core dependencies
hold none, restricted packages are imported only by their adapters, and the engine's core
imports with core dependencies only.

These tests need no research package, so they run in the product CI job, which installs
no `research` group, and in the full one.
"""

import subprocess
import sys
import tomllib

import pytest
from import_graph import (
    ENGINE_CORE,
    OPTIONAL_PACKAGES,
    PRODUCT_ROOTS,
    REPO,
    RESEARCH_MODULES,
    RESEARCH_PACKAGES,
    RESTRICTED_ADAPTERS,
    all_modules,
    closure,
    imports_of,
    is_under,
    lazy_closure,
    module_file,
    research_reached,
)

# Never in the product's dependency closure (AGPL-3.0, GPL). `research` group only.
COPYLEFT = {"ultralytics", "ultralytics-thop"}
# Dependency groups a product install may take; `research` and `train` are not product.
PRODUCT_GROUPS = ("rfdetr", "embedding")
# Opt-in product features that core must not install for every run.
OPT_IN = {"transformers", "umap-learn", "torchvision", "pillow", "rfdetr", "trackers"}


def test_every_product_root_exists() -> None:
    missing = [m for m in PRODUCT_ROOTS if module_file(m) is None]
    assert not missing, missing


@pytest.mark.parametrize("module", PRODUCT_ROOTS)
def test_a_product_module_imports_no_research_code_even_lazily(module: str) -> None:
    bad = sorted(
        m
        for m in imports_of(module, lazy=True)
        if is_under(m, RESEARCH_MODULES) or m.split(".")[0] in RESEARCH_PACKAGES
    )
    assert not bad, f"{module} imports research code: {bad}"


def test_the_product_import_closure_reaches_no_research_code() -> None:
    reached = research_reached(closure(PRODUCT_ROOTS))
    assert not reached, "\n".join(reached)


def test_no_product_path_reaches_research_code_even_lazily() -> None:
    # A lazy import in a module the roots load (bfcv.video once reached bfcv.calibration
    # this way) is a product path too; the wheel leaves research code out (audit C2).
    reached = research_reached(lazy_closure(PRODUCT_ROOTS))
    assert not reached, "\n".join(reached)


def test_the_firewall_sees_the_research_line() -> None:
    # The same walk from the research CLI must find it: the checks above are not vacuous.
    reached = research_reached(closure(["bfcv.research_cli"]))
    assert any(r.startswith("ultralytics") for r in reached)
    assert any(r.startswith("bfcv.pipeline") for r in reached)


def test_restricted_packages_are_imported_only_by_their_adapters() -> None:
    # docs/decisions.md, D2: the firewall follows dependencies, not module locations.
    bad = []
    for module in all_modules():
        for name in imports_of(module, lazy=True):
            top = name.split(".")[0]
            if top in RESTRICTED_ADAPTERS and module not in RESTRICTED_ADAPTERS[top]:
                bad.append(f"{module} imports {top}")
    assert not bad, "\n".join(bad)


def test_every_restricted_adapter_exists_and_imports_its_package() -> None:
    for package, adapters in RESTRICTED_ADAPTERS.items():
        for module in adapters:
            assert module_file(module) is not None, module
            tops = {m.split(".")[0] for m in imports_of(module, lazy=True)}
            assert package in tops, f"{module} no longer imports {package}; drop it"


def test_every_engine_core_module_exists() -> None:
    missing = [m for m in ENGINE_CORE if module_file(m) is None]
    assert not missing, missing


def test_the_engine_core_imports_with_core_dependencies_only() -> None:
    parent = closure(ENGINE_CORE)
    reached = sorted(m for m in parent if m.split(".")[0] in OPTIONAL_PACKAGES)
    assert not reached, reached


def test_the_optional_package_check_is_not_vacuous() -> None:
    parent = closure(["bfcv.detection"])
    assert any(m.split(".")[0] in OPTIONAL_PACKAGES for m in parent)


PROBE = """
import sys
from pathlib import Path

import yaml

from bfcv import cli

configs = sorted(Path("configs").glob("*.yaml"))
parsed = 0
for path in configs:
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, dict):
        continue
    for command in ("run", "render"):
        try:
            kind = cli.config_kind(command, path.stem, raw)
        except cli.ConfigError:
            continue
        cli.parse_config(kind, path.stem, raw)
        parsed += 1
assert parsed >= 10, parsed
assert cli.build_parser().parse_args(["run", "x"]).command == "run"
banned = ("ultralytics", "thop", "lap", "rtmlib", "onnxruntime", "mediapipe")
research = ("bfcv.detection", "bfcv.touch", "bfcv.lines", "bfcv.pipeline", "bfcv.calibration",
            "bfcv.research_cli")
loaded = sorted(
    m for m in sys.modules
    if m.split(".")[0] in banned or any(m == r or m.startswith(r + ".") for r in research)
)
assert not loaded, loaded
print(parsed)
"""


def test_the_cli_and_product_config_parsing_never_load_ultralytics() -> None:
    # A fresh interpreter: this process may have imported research code for other tests.
    done = subprocess.run(
        [sys.executable, "-c", PROBE], cwd=REPO, capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr
    assert int(done.stdout.strip()) >= 10


def _pyproject() -> dict:
    return tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf8"))


def _group(project: dict, name: str) -> set[str]:
    """The package names of a dependency group, ``include-group`` entries expanded."""
    names: set[str] = set()
    for entry in project["dependency-groups"][name]:
        if isinstance(entry, dict):
            names |= _group(project, entry["include-group"])
        else:
            names.add(_name(entry))
    return names


def _name(requirement: str) -> str:
    for stop in "=<>!~[ ;":
        requirement = requirement.split(stop)[0]
    return requirement.strip().lower()


def test_the_core_dependencies_hold_no_copyleft_or_research_package() -> None:
    project = _pyproject()
    core = {_name(r) for r in project["project"]["dependencies"]}
    research = _group(project, "research")
    assert not core & COPYLEFT
    assert not core & research, core & research
    assert COPYLEFT <= research | {"ultralytics-thop"}


def test_the_core_dependencies_leave_the_opt_in_features_to_their_groups() -> None:
    project = _pyproject()
    core = {_name(r) for r in project["project"]["dependencies"]}
    assert not core & OPT_IN, core & OPT_IN
    assert {"transformers", "torchvision", "pillow"} <= _group(project, "embedding")
    assert _group(project, "embedding") <= _group(project, "research")


def test_the_wheel_installs_the_product_command_only() -> None:
    scripts = _pyproject()["project"]["scripts"]
    # The research CLI runs from the source tree (`python -m bfcv.research_cli`), audit C2.
    assert scripts == {"bfcv": "bfcv.cli:main"}


def _locked_product_closure() -> set[str]:
    """Every package the lock resolves for the product: the core dependencies and the
    product groups, followed through the lock with the extras each edge asks for
    (``rfdetr[train]`` sits in the `train` group, so its extra is not followed)."""
    lock = tomllib.loads((REPO / "uv.lock").read_text(encoding="utf8"))
    by_name: dict[str, list[dict]] = {}
    for p in lock["package"]:
        by_name.setdefault(p["name"], []).append(p)
    root = by_name["bfcv"][0]
    edges = list(root.get("dependencies", []))
    for group in PRODUCT_GROUPS:
        edges += root.get("dev-dependencies", {}).get(group, [])
    seen: set[tuple[str, str | None]] = set()
    while edges:
        edge = edges.pop()
        for extra in [None, *edge.get("extra", [])]:
            if (edge["name"], extra) in seen:
                continue
            seen.add((edge["name"], extra))
            for p in by_name.get(edge["name"], []):
                if extra is None:
                    edges += p.get("dependencies", [])
                else:
                    edges += p.get("optional-dependencies", {}).get(extra, [])
    return {name for name, _ in seen}


def test_the_locked_product_install_holds_no_copyleft_package() -> None:
    product = _locked_product_closure()
    assert {"torch", "rfdetr", "trackers", "transformers", "umap-learn"} <= product
    assert not product & COPYLEFT, product & COPYLEFT


def test_the_locked_research_group_still_holds_ultralytics() -> None:
    lock = tomllib.loads((REPO / "uv.lock").read_text(encoding="utf8"))
    root = next(p for p in lock["package"] if p["name"] == "bfcv")
    assert "ultralytics" in {d["name"] for d in root["dev-dependencies"]["research"]}


def test_linux_torch_is_not_pinned_to_the_cpu_index() -> None:
    # A Linux GPU server must get the CUDA build (audit 1.1, Deployability).
    sources = _pyproject().get("tool", {}).get("uv", {}).get("sources", {})
    assert "torch" not in sources and "torchvision" not in sources
    lock = (REPO / "uv.lock").read_text(encoding="utf8")
    assert "+cpu" not in lock
