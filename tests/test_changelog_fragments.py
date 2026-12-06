"""Changelog fragments in changelog.d follow the naming in changelog.d/README.md (#180)."""

import importlib.util
import os
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FRAGMENTS = ROOT / "changelog.d"
TYPES = ("added", "changed", "deprecated", "removed", "fixed", "security")
NAME = re.compile(rf"^(\d+|\+[a-z0-9][a-z0-9-]*)\.({'|'.join(TYPES)})(\.\d+)?\.md$")


def fragments():
    return [p for p in FRAGMENTS.iterdir() if p.name != "README.md"]


def test_fragment_names():
    bad = [p.name for p in fragments() if not NAME.match(p.name)]
    assert not bad, f"rename to <issue>.<type>.md or +<slug>.<type>.md: {bad}"


def test_fragments_are_not_empty():
    empty = [p.name for p in fragments() if not p.read_text().strip()]
    assert not empty


def test_fragment_types_match_towncrier_config():
    config = (ROOT / "pyproject.toml").read_text()
    configured = re.findall(
        r'\[\[tool\.towncrier\.type\]\]\s*directory = "(\w+)"', config
    )
    assert tuple(configured) == TYPES


def test_changelog_has_the_towncrier_marker():
    assert (
        "<!-- towncrier release notes start -->" in (ROOT / "CHANGELOG.md").read_text()
    )


# The pull-request check run by .github/workflows/changelog.yml (#187).


def _load_check_script():
    path = ROOT / ".github" / "scripts" / "check_changelog.py"
    spec = importlib.util.spec_from_file_location("check_changelog", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


check_changelog = _load_check_script()
CODE = ("M", "crimm/Modeller/TopoLoader.py")


@pytest.mark.parametrize(
    "changes, labels, ok",
    [
        ([CODE], [], False),
        ([CODE, ("A", "changelog.d/187.fixed.md")], [], True),
        ([CODE, ("M", "changelog.d/187.fixed.md")], [], True),
        ([CODE], ["bug", "no-changelog"], True),
        # Neither the README nor a deleted fragment counts as an entry.
        ([CODE, ("M", "changelog.d/README.md")], [], False),
        ([CODE, ("D", "changelog.d/43.fixed.md")], [], False),
        # A deleted data file is a change to the package too (#160).
        ([("D", "crimm/Data/residues.xml")], [], False),
        # Nothing under crimm/: tests, docs and CI need no fragment.
        ([("M", "tests/test_topology.py"), ("M", "docs/dev/ROADMAP.md")], [], True),
        ([("A", ".github/workflows/changelog.yml")], [], True),
        # Only the package directory counts, not a path that starts with "crimm".
        ([("M", "crimm_notes.md")], [], True),
    ],
)
def test_check_needs_fragment_or_label(changes, labels, ok):
    assert check_changelog.check(changes, labels)[0] is ok


def test_check_failure_says_how_to_fix():
    ok, message = check_changelog.check([CODE], [])
    assert not ok
    assert "changelog.d/" in message and "no-changelog" in message
    assert CODE[1] in message


def _git(cwd, *args):
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout.strip()


def test_changed_files_reads_the_branch_diff(tmp_path):
    """The diff is base...head: commits on master after the branch point are not counted."""
    _git(tmp_path, "init", "-q", "-b", "master")
    _git(tmp_path, "config", "user.email", "ci@example.com")
    _git(tmp_path, "config", "user.name", "ci")
    _git(tmp_path, "config", "commit.gpgsign", "false")
    (tmp_path / "crimm").mkdir()
    (tmp_path / "crimm" / "a.py").write_text("a = 1\n")
    (tmp_path / "crimm" / "old name.py").write_text("b = 2\n")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "base")
    _git(tmp_path, "checkout", "-q", "-b", "feature")
    (tmp_path / "crimm" / "a.py").write_text("a = 2\n")
    _git(tmp_path, "mv", "crimm/old name.py", "crimm/new name.py")
    _git(tmp_path, "commit", "-q", "-am", "change")
    head = _git(tmp_path, "rev-parse", "HEAD")
    _git(tmp_path, "checkout", "-q", "master")
    (tmp_path / "changelog.d").mkdir()
    (tmp_path / "changelog.d" / "1.fixed.md").write_text("On master only.\n")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "master moves on")
    base = _git(tmp_path, "rev-parse", "HEAD")

    old_cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        changes = check_changelog.changed_files(base, head)
    finally:
        os.chdir(old_cwd)
    # A rename is reported as a deletion and an addition; the path with a space is kept.
    assert sorted(changes) == [
        ("A", "crimm/new name.py"),
        ("D", "crimm/old name.py"),
        ("M", "crimm/a.py"),
    ]
    assert check_changelog.check(changes, [])[0] is False
