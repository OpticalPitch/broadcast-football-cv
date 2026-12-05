"""tools/licences.py: licence detection, the policy and the check, without installing
anything (the CI job `licences` runs the real check on the product install)."""

from __future__ import annotations

import importlib.util
import sys
from email.message import Message
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parents[1] / "tools" / "licences.py"
_spec = importlib.util.spec_from_file_location("licences", TOOL)
assert _spec is not None and _spec.loader is not None
lic = importlib.util.module_from_spec(_spec)
sys.modules["licences"] = lic
_spec.loader.exec_module(lic)


def meta(
    expression: str | None = None, licence: str | None = None, classifiers: tuple[str, ...] = ()
) -> Message:
    m = Message()
    if expression is not None:
        m["License-Expression"] = expression
    if licence is not None:
        m["License"] = licence
    for c in classifiers:
        m["Classifier"] = c
    return m


POLICY = lic.Policy.from_dict(
    {
        "allowed": ["MIT", "BSD-3-Clause", "Apache-2.0", "Apache-2.0 WITH LLVM-exception"],
        "override": {"oddpkg": {"licence": "BSD-3-Clause", "version": "1.0", "source": "LICENSE"}},
        "exception": {"nvidia-*": "self-operation only"},
    }
)


def run(components: list, installed: dict, marker_holds: bool = True) -> dict[str, tuple]:
    results = lic.check(components, installed.get, POLICY, lambda marker: marker_holds)
    return {(r.name, r.version): (r.status, r.licence) for r in results}


@pytest.mark.parametrize(
    ("m", "expected"),
    [
        (meta(expression="MIT"), "MIT"),
        (meta(expression="MPL-2.0 AND MIT", licence="ignored"), "MPL-2.0 AND MIT"),
        (meta(licence="Apache 2.0"), "Apache-2.0"),
        (meta(licence="BSD-3-Clause"), "BSD-3-Clause"),  # an expression in `License`
        (meta(licence="MPL-2.0 AND MIT"), "MPL-2.0 AND MIT"),
        (meta(licence="BSD 3-Clause License\n\nCopyright (c) ..."), "BSD-3-Clause"),
        (meta(classifiers=("License :: OSI Approved :: MIT License",)), "MIT"),
        (meta(classifiers=("License :: OSI Approved :: BSD License",)), None),
        (meta(licence="Dual License"), None),
        (meta(licence="Copyright (c) 2015, someone\nAll rights reserved."), None),
        (
            meta(
                classifiers=(
                    "License :: OSI Approved :: MIT License",
                    "License :: OSI Approved :: Apache Software License",
                )
            ),
            None,
        ),
        (meta(), None),
    ],
)
def test_declared_reads_the_metadata_or_gives_up(m: Message, expected: str | None) -> None:
    assert lic.declared(m) == expected


def test_terms_and_is_allowed() -> None:
    assert lic.terms("A AND B OR C") == [["A", "B"], ["C"]]
    assert lic.terms("Apache-2.0 WITH LLVM-exception") == [["Apache-2.0 WITH LLVM-exception"]]
    allowed = POLICY.allowed
    assert lic.is_allowed("BSD-3-Clause AND Apache-2.0 WITH LLVM-exception", allowed)
    assert lic.is_allowed("GPL-3.0-only OR MIT", allowed)
    assert not lic.is_allowed("MIT AND GPL-3.0-only", allowed)
    with pytest.raises(ValueError, match="parentheses"):
        lic.terms("(MIT OR BSD-3-Clause) AND Apache-2.0")


def test_check_statuses() -> None:
    C = lic.Component
    components = [
        C("good", "1.0"),
        C("gpl", "2.0"),
        C("mystery", "1.0"),
        C("oddpkg", "1.0"),
        C("nvidia-cublas", "13.0", "sys_platform == 'linux'"),
        C("gone", "1.0"),
    ]
    installed = {
        "good": ("1.0", meta(expression="MIT")),
        "gpl": ("2.0", meta(expression="GPL-3.0-only")),
        "mystery": ("1.0", meta(classifiers=("License :: OSI Approved :: BSD License",))),
        "oddpkg": ("1.0", meta()),
    }
    got = run(components, installed)
    assert got[("good", "1.0")] == (lic.OK, "MIT")
    assert got[("gpl", "2.0")] == (lic.NOT_ALLOWED, "GPL-3.0-only")
    assert got[("mystery", "1.0")] == (lic.UNKNOWN, None)
    assert got[("oddpkg", "1.0")] == (lic.OVERRIDE, "BSD-3-Clause")
    assert got[("nvidia-cublas", "13.0")] == (lic.EXCEPTION, None)
    assert got[("gone", "1.0")] == (lic.MISSING, None)


def test_an_override_for_another_version_fails() -> None:
    got = run([lic.Component("oddpkg", "1.1")], {"oddpkg": ("1.1", meta())})
    assert got[("oddpkg", "1.1")] == (lic.STALE_OVERRIDE, "BSD-3-Clause")


def test_a_marker_that_does_not_hold_skips_the_package() -> None:
    components = [lic.Component("triton", "3.7", "sys_platform == 'linux'")]
    assert run(components, {}, marker_holds=False)[("triton", "3.7")][0] == lic.OTHER_PLATFORM


def test_another_installed_version_fails_even_with_a_marker() -> None:
    # The marker holds, so the locked version should be the installed one.
    components = [lic.Component("av", "18.1.0", "python_full_version < '3.12'")]
    got = run(components, {"av": ("18.1.1", meta(expression="BSD-3-Clause"))})
    assert got[("av", "18.1.0")][0] == lic.MISSING


def test_unknown_policy_keys_fail_loudly() -> None:
    with pytest.raises(ValueError, match="unknown keys"):
        lic.Policy.from_dict({"allowed": [], "alowed": []})
    with pytest.raises(ValueError, match="unknown keys"):
        lic.Policy.from_dict(
            {
                "allowed": [],
                "override": {"x": {"licence": "MIT", "version": "1", "source": "", "y": 1}},
            }
        )


def test_the_policy_file_is_consistent() -> None:
    policy = lic.Policy.load()
    assert not {"GPL-2.0-only", "GPL-3.0-only", "AGPL-3.0-only", "LGPL-3.0-only"} & policy.allowed
    for name, o in policy.override.items():
        assert lic.is_allowed(o.licence, policy.allowed), name
    assert policy.exception_for("nvidia-cudnn-cu13") is not None
    assert policy.exception_for("ultralytics") is None


def test_the_sbom_carries_licences_and_statuses() -> None:
    sbom = {"components": [{"name": "good", "version": "1.0"}, {"name": "x", "version": "2"}]}
    results = [lic.Result("good", "1.0", lic.OK, "MIT")]
    out = lic.with_licences(sbom, results)
    assert out["components"][0]["licenses"] == [{"expression": "MIT"}]
    assert {"name": "opticalpitch:licence-status", "value": "ok"} in out["components"][0][
        "properties"
    ]
    assert "licenses" not in out["components"][1]
