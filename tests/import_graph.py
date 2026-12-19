"""Static import graph of ``src/bfcv`` and ``tests``, for the licence firewall.

Read from the AST, nothing imported. ``tests/test_import_firewall.py`` checks the product
against it; ``tests/conftest.py`` uses it to leave out the research tests when the
``research`` dependency group is not installed (the product CI job).
"""

from __future__ import annotations

import ast
from collections.abc import Iterable
from functools import cache
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
TESTS = REPO / "tests"

# CLAUDE.md, "Strict Separation": no product module may import these, even lazily.
RESEARCH_MODULES = (
    "bfcv.detection",
    "bfcv.touch",
    "bfcv.lines",
    "bfcv.pipeline",
    "bfcv.calibration",
    "bfcv.research_cli",
)
# Third-party packages of the `research` group (pyproject.toml); `ultralytics` and `thop`
# (ultralytics-thop) are AGPL-3.0.
RESEARCH_PACKAGES = ("ultralytics", "thop", "lap", "rtmlib", "onnxruntime", "mediapipe")
# Firewall by dependency (docs/decisions.md, D2). A restricted package (copyleft, or
# terms that limit use) may be imported only by one of these adapter modules, so shared
# algorithms stay usable without it. Add an adapter here only with its licence row in
# docs/licensing.md.
RESTRICTED_ADAPTERS = {
    "ultralytics": ("bfcv.detection",),
    "rtmlib": ("bfcv.touch.pose",),
    "mediapipe": ("bfcv.touch.pose_mediapipe",),
    "onnxruntime": (),
    "lap": (),
    "thop": (),
}
# Every package outside the core dependencies (pyproject.toml groups). The engine's core
# modules must import with core dependencies only.
OPTIONAL_PACKAGES = (
    *RESTRICTED_ADAPTERS,
    "rfdetr",
    "trackers",
    "supervision",
    "transformers",
    "umap",
    "torchvision",
    "PIL",
    "matplotlib",
    "streamlit",
    "roboflow",
)
# The research engine's core: contracts, the stage runner, the registry. Stage adapters
# (detection, tracking, calibration) may import optional packages lazily; these may not
# reach one at import time.
ENGINE_CORE = (
    "bfcv.registry",
    "bfcv.engine",
    "bfcv.engine.schema",
    "bfcv.engine.run",
    "bfcv.engine.__main__",
    "bfcv.engine.ingest",
    "bfcv.engine.shots",
    "bfcv.engine.detect",
    "bfcv.engine.bench_detection",
    "bfcv.engine.track",
    "bfcv.engine.bench_tracking",
    "bfcv.engine.motion",
    "bfcv.engine.ball",
    "bfcv.engine.bench_ball",
    "bfcv.engine.bench_ball_gaps",
    "bfcv.engine.teams",
    "bfcv.engine.bench_teams",
    "bfcv.engine.calibrate",
    "bfcv.engine.bench_calibration",
    "bfcv.engine.assemble",
    "bfcv.engine.bench_assembly",
    "bfcv.engine.bench_pipeline",
    "bfcv.engine.possession",
    "bfcv.engine.exports",
    "bfcv.engine.possession_eval",
    "bfcv.engine.bench_possession_g",
    "bfcv.engine.possession_windows",
    "bfcv.engine.bench_possession_e",
    "bfcv.engine.bench_possession_e2",
    "bfcv.engine.annotations",
    "bfcv.render.clip_view",
    "bfcv.render.clip_page",
)

# The product: entry point, runs and the module families CLAUDE.md names. Their own
# source must not import a research module anywhere, lazily included.
PRODUCT_ROOTS = (
    "bfcv.cli",
    "bfcv.pilot_runs",
    "bfcv.pilot",
    "bfcv.pilot.after_kick",
    "bfcv.pilot.briefing",
    "bfcv.pilot.camera",
    "bfcv.pilot.evaluation",
    "bfcv.pilot.models",
    "bfcv.pilot.prelabels",
    "bfcv.pilot.report",
    "bfcv.pilot_report",
    "bfcv.player_detector",
    "bfcv.workspace",
    "bfcv.team",
    "bfcv.team_embedding",
    "bfcv.team_feature",
    "bfcv.team_review",
    "bfcv.soccertrack",
    "bfcv.soccertrack_calibration",
    "bfcv.soccertrack_dataset",
    "bfcv.soccertrack_demo",
    "bfcv.soccertrack_labels",
    "bfcv.soccertrack_marks",
    "bfcv.soccertrack_positions",
    "bfcv.soccertrack_seeds",
    "bfcv.render",
    "bfcv.render.briefing",
    "bfcv.render.charts",
    "bfcv.render.demo",
    "bfcv.render.pdf",
    "bfcv.render.report",
    "bfcv.render.theme",
    "bfcv.render.topview",
    "bfcv.detection_rfdetr",
    "bfcv.tracking",
    "bfcv.tracklets",
    "bfcv.tiling",
    "bfcv.pitch",
    "bfcv.pitch_control",
    "bfcv.interfaces",
    "bfcv.determinism",
)


def is_under(module: str, prefixes: Iterable[str]) -> bool:
    """True if ``module`` is one of ``prefixes`` or inside one of them."""
    return any(module == p or module.startswith(p + ".") for p in prefixes)


def module_file(module: str) -> Path | None:
    """The source file of a ``bfcv`` module or a top-level test module, if any."""
    root = SRC if module.split(".")[0] == "bfcv" else TESTS
    base = root.joinpath(*module.split("."))
    if (base / "__init__.py").is_file():
        return base / "__init__.py"
    if base.with_suffix(".py").is_file():
        return base.with_suffix(".py")
    return None


def _type_checking(node: ast.If) -> bool:
    test = node.test
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
    )


def _import_nodes(tree: ast.Module, lazy: bool) -> list[ast.Import | ast.ImportFrom]:
    """Import statements at module level, and with ``lazy`` inside functions too; never
    those under ``if TYPE_CHECKING:``, which do not run."""
    found: list[ast.Import | ast.ImportFrom] = []

    def visit(nodes: Iterable[ast.stmt]) -> None:
        for n in nodes:
            if isinstance(n, ast.Import | ast.ImportFrom):
                found.append(n)
            elif isinstance(n, ast.If) and _type_checking(n):
                visit(n.orelse)
            elif isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef):
                if lazy:
                    visit(n.body)
            else:
                for field in ("body", "orelse", "finalbody", "handlers"):
                    child = getattr(n, field, None)
                    if isinstance(child, list):
                        visit([c for c in child if isinstance(c, ast.stmt)])
                    if field == "handlers" and isinstance(child, list):
                        for h in child:
                            visit(h.body)

    visit(tree.body)
    return found


@cache
def imports_of(module: str, lazy: bool = False) -> frozenset[str]:
    """Absolute names ``module`` imports (modules, and ``from`` targets that are
    modules), plus its parent packages, which Python imports first."""
    path = module_file(module)
    if path is None:
        return frozenset()
    tree = ast.parse(path.read_text(encoding="utf8"))
    package = module.split(".") if path.name == "__init__.py" else module.split(".")[:-1]
    out: set[str] = set()
    for n in _import_nodes(tree, lazy):
        if isinstance(n, ast.Import):
            out |= {a.name for a in n.names}
            continue
        base = n.module or ""
        if n.level:
            parent = package[: len(package) - (n.level - 1)]
            base = ".".join([*parent, *([n.module] if n.module else [])])
        out.add(base)
        out |= {f"{base}.{a.name}" for a in n.names if module_file(f"{base}.{a.name}")}
    parts = module.split(".")
    out |= {".".join(parts[:i]) for i in range(1, len(parts))}
    return frozenset(m for m in out if m)


def closure(roots: Iterable[str], lazy_roots: bool = False) -> dict[str, str | None]:
    """Every module reached from ``roots`` by module-level imports, mapped to the module
    that first imported it (None for a root). With ``lazy_roots``, the roots' own lazy
    imports count too. Third-party modules are kept, not followed."""
    roots = list(roots)
    parent: dict[str, str | None] = {r: None for r in roots}
    stack = list(roots)
    while stack:
        m = stack.pop()
        if module_file(m) is None:
            continue
        for d in imports_of(m, lazy=lazy_roots and parent[m] is None):
            if d not in parent:
                parent[d] = m
                stack.append(d)
    return parent


def lazy_closure(roots: Iterable[str]) -> dict[str, str | None]:
    """Like ``closure``, but following lazy imports in every module, not only the roots:
    every module some run of the roots may load, mapped to the module that first imported
    it. Third-party modules are kept, not followed."""
    roots = list(roots)
    parent: dict[str, str | None] = {r: None for r in roots}
    stack = list(roots)
    while stack:
        m = stack.pop()
        if module_file(m) is None:
            continue
        for d in imports_of(m, lazy=True):
            if d not in parent:
                parent[d] = m
                stack.append(d)
    return parent


def chain(module: str, parent: dict[str, str | None]) -> str:
    """``module <- importer <- ... <- root``."""
    links = [module]
    while parent.get(links[-1]) is not None:
        links.append(parent[links[-1]])  # type: ignore[arg-type]
    return " <- ".join(links)


def research_reached(parent: dict[str, str | None]) -> list[str]:
    """The research modules and packages in a closure, each with its import chain."""
    return sorted(
        chain(m, parent)
        for m in parent
        if is_under(m, RESEARCH_MODULES) or m.split(".")[0] in RESEARCH_PACKAGES
    )


def is_research_test(path: Path) -> bool:
    """True if collecting or running the test module ``path`` reaches research code: its
    own imports (lazy ones too) and the module-level imports they lead to."""
    return bool(research_reached(closure([path.stem], lazy_roots=True)))


def all_modules() -> list[str]:
    """Every ``bfcv`` module in the source tree."""
    out = []
    for path in sorted(SRC.rglob("*.py")):
        parts = list(path.relative_to(SRC).with_suffix("").parts)
        if parts[-1] == "__init__":
            parts = parts[:-1]
        out.append(".".join(parts))
    return out
