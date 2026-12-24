"""Guard that every file the build ships can trigger a release.

The version bump in ``.github/workflows/version-bump.yml`` runs only for files
that match its ``on.push.paths`` filter.  A shipped file that the filter does
not match changes without a release, so ``pyproject.toml`` (what ships),
``MANIFEST.in`` (what the sdist adds) and that filter must agree.  This test
builds the real sdist and wheel and fails, naming the file, when a shipped file
is not matched.

``README.md`` is the one exception, listed in ``ALLOWED_UNMATCHED``: it only
feeds the PyPI long description, and doc-only pushes must release nothing.
"""

import re
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
VERSION_BUMP = REPO / ".github" / "workflows" / "version-bump.yml"

# Shipped on purpose but deliberately outside the filter (see the docstring).
ALLOWED_UNMATCHED = {"README.md"}

# Build output, VCS data and local environments: not part of the source tree.
SKIPPED = (
    ".git",
    "build",
    "dist",
    "__pycache__",
    ".tox",
    ".nox",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "venv",
    "env",
    "*.egg-info",
    "*.pyc",
)

# Where Windows allows symlinks, build links python.exe into its environment.
# Conda's Python then cannot find the DLL behind ctypes, and pip crashes, so
# make build copy the interpreter instead.
BUILD = ("-m", "build") if sys.platform != "win32" else (
    "-c",
    "import sys, build.env, build.__main__ as cli; "
    "build.env._fs_supports_symlink = lambda: False; "
    "cli.main(sys.argv[1:], 'python -m build')",
)


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())


def _pattern_text(value: str) -> str:
    value = value.strip()
    if value[:1] in {"'", '"'}:
        end = value.find(value[0], 1)
        assert end > 0, f"unterminated quote in the paths filter: {value!r}"
        return value[1:end]
    return value.split(" #", 1)[0].strip()


def _read_paths_filter() -> list:
    """Return the patterns under ``on.push.paths`` in version-bump.yml."""
    lines = VERSION_BUMP.read_text(encoding="utf-8").splitlines()

    def block(key: str, start: int, parent_indent: int) -> int:
        pattern = re.compile(rf"^(?P<indent> *){re.escape(key)}: *$")
        for index in range(start, len(lines)):
            match = pattern.match(lines[index])
            if match and len(match.group("indent")) > parent_indent:
                return index
        raise AssertionError(
            f"{VERSION_BUMP.name} has no '{key}:' block in the expected place; "
            "this test reads the release filter from on.push.paths."
        )

    on = block("on", 0, -1)
    push = block("push", on + 1, _indent(lines[on]))
    paths = block("paths", push + 1, _indent(lines[push]))
    indent = _indent(lines[paths])

    patterns = []
    for line in lines[paths + 1 :]:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if _indent(line) <= indent:
            break
        match = re.fullmatch(r" *- +(?P<value>.+)", line)
        assert match, f"cannot read this line of the paths filter: {line!r}"
        patterns.append(_pattern_text(match.group("value")))
    assert patterns, "on.push.paths in version-bump.yml is empty"
    return patterns


def _glob(pattern: str) -> re.Pattern:
    """Turn a GitHub paths pattern into a regex; ``**`` crosses folders."""
    assert not any(char in pattern for char in "[]{}"), (
        f"the paths filter uses a pattern this test does not model: {pattern!r}"
    )
    regex = []
    index = 0
    while index < len(pattern):
        if pattern.startswith("**/", index):
            regex.append("(?:[^/]+/)*")
            index += 3
        elif pattern.startswith("**", index):
            regex.append(".*")
            index += 2
        elif pattern[index] == "*":
            regex.append("[^/]*")
            index += 1
        elif pattern[index] == "?":
            regex.append("[^/]")
            index += 1
        else:
            regex.append(re.escape(pattern[index]))
            index += 1
    return re.compile("".join(regex) + r"\Z")


def _compile(patterns):
    """Compile the filter in its file order, negatives marked."""
    compiled = []
    for pattern in patterns:
        negative = pattern.startswith("!")
        compiled.append((negative, _glob(pattern[1:] if negative else pattern)))
    return compiled


def _build(tmp_path: Path):
    """Copy the tree, build the sdist and wheel, return both archives."""
    source = tmp_path / "source"
    shutil.copytree(REPO, source, ignore=shutil.ignore_patterns(*SKIPPED))
    dist = tmp_path / "dist"
    result = subprocess.run(
        [sys.executable, *BUILD, "--outdir", str(dist)],
        cwd=source,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (
        "python -m build failed, so the shipped files cannot be checked "
        "(install the dev extras, which provide build):\n"
        f"{result.stdout}\n{result.stderr}"
    )
    sdists = sorted(dist.glob("*.tar.gz"))
    wheels = sorted(dist.glob("*.whl"))
    assert len(sdists) == 1 and len(wheels) == 1, (
        f"expected one sdist and one wheel, got {sdists} and {wheels}"
    )
    return sdists[0], wheels[0]


def _sdist_files(archive: Path) -> set:
    prefix = archive.name.removesuffix(".tar.gz") + "/"
    with tarfile.open(archive) as tar:
        names = [member.name for member in tar.getmembers() if member.isfile()]
    assert names, f"{archive.name} holds no files"
    outside = [name for name in names if not name.startswith(prefix)]
    assert not outside, f"{archive.name} has paths outside {prefix!r}: {outside}"

    shipped = set()
    for name in names:
        path = name[len(prefix) :]
        # Setuptools writes these into the sdist; a tracked copy is a real file.
        generated = any(part.endswith(".egg-info") for part in path.split("/")) or (
            path in {"PKG-INFO", "setup.cfg"} and not (REPO / path).exists()
        )
        if not generated:
            shipped.add(path)
    return shipped


def _wheel_files(archive: Path) -> set:
    with zipfile.ZipFile(archive) as wheel:
        names = [name for name in wheel.namelist() if not name.endswith("/")]
    assert names, f"{archive.name} holds no files"

    shipped = set()
    for name in names:
        top = name.split("/", 1)[0]
        if top.endswith((".dist-info", ".data")):
            continue  # generated metadata, built from files the filter covers
        assert (REPO / "src" / name).is_file(), (
            f"{archive.name} ships {name!r}, which has no file under src/; "
            "update this test if the package layout changed."
        )
        shipped.add(f"src/{name}")
    return shipped


def test_every_shipped_file_matches_the_release_filter(tmp_path):
    compiled = _compile(_read_paths_filter())
    sdist, wheel = _build(tmp_path)

    shipped = _sdist_files(sdist) | _wheel_files(wheel)
    assert {"pyproject.toml", "src/SearchLibrium/__init__.py"} <= shipped, (
        f"the build did not ship the files this test relies on: {sorted(shipped)}"
    )

    def matched(path: str) -> bool:
        # GitHub applies the list in order: the last matching pattern wins.
        result = False
        for negative, regex in compiled:
            if regex.match(path):
                result = not negative
        return result

    unmatched = sorted(
        path for path in shipped if path not in ALLOWED_UNMATCHED and not matched(path)
    )
    assert not unmatched, (
        "these files ship but no path in on.push.paths matches them, so a "
        "change to them would not reach PyPI:\n  "
        + "\n  ".join(unmatched)
        + "\nAdd a matching entry to .github/workflows/version-bump.yml, or "
        "stop shipping the file."
    )
