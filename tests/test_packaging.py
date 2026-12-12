"""The distribution metadata a PyPI upload actually requires.

Every rule here was written against a measured failure of this project's own build,
not from a checklist. They are cheap (they read ``pyproject.toml``; nothing is built)
and they cover the half of "does it ship?" that the test suite, the linters and the
examples all pass straight through:

* a dependency written as a direct URL makes PyPI *reject the upload* — the file
  is uploaded, parsed, and refused, so the failure arrives after everything green;
* a ``readme``/``license-files`` entry naming a file that is not there fails at
  build time on a clean checkout but not in an editable install;
* missing classifiers/URLs cost nothing at build time and produce a landing page
  with no license, no home, and no issue tracker.

The sibling ``test_docs_links.py`` covers the README's *contents* once it becomes
that landing page.
"""

import re
import tomllib
from pathlib import Path
from typing import Any, Dict, List, cast

_REPO = Path(__file__).resolve().parent.parent
_PYPROJECT = _REPO / "pyproject.toml"


def _project() -> Dict[str, Any]:
    with _PYPROJECT.open("rb") as fh:
        return cast(Dict[str, Any], tomllib.load(fh)["project"])


def _every_requirement() -> List[str]:
    """Core dependencies plus every extra's — PyPI validates all of them alike."""
    project = _project()
    requirements = list(project.get("dependencies", []))
    for extra in project.get("optional-dependencies", {}).values():
        requirements.extend(extra)
    return requirements


def test_no_requirement_is_a_direct_url() -> None:
    """A ``name @ git+https://...`` requirement is refused by PyPI at upload time.

    Warehouse validates every ``Requires-Dist`` and rejects any whose requirement
    carries a URL — ``warehouse/forklift/metadata.py``, "Can't have direct
    dependency: {req}". It applies to extras exactly as to core dependencies, which
    is the trap: an extra nobody installs still blocks the whole upload.

    An unpublished dependency therefore cannot be reached by an extra at all. Name
    it plainly (``foo``) and document how to obtain it, or drop the extra.
    """
    direct = [req for req in _every_requirement() if "@" in req and "://" in req.split("@", 1)[1]]

    assert not direct, f"PyPI rejects direct-URL requirements: {direct}"


def test_the_declared_readme_and_license_files_exist() -> None:
    """``readme`` / ``license-files`` name files that are actually in the tree.

    Both are read at BUILD time, so an editable install never notices a missing one;
    the failure surfaces on the clean checkout that builds the release artifact.
    """
    project = _project()
    declared = [project["readme"], *project.get("license-files", [])]
    missing = [name for name in declared if not (_REPO / name).exists()]

    assert not missing, f"pyproject names files that do not exist: {missing}"


def test_the_landing_page_metadata_is_present() -> None:
    """Description, license, classifiers and URLs — the PyPI page's whole frame.

    Each is optional to the build and free to omit, which is why all four went
    missing at once: the wheel builds identically without them and the gap is only
    visible on the published page.
    """
    project = _project()
    missing = [key for key in ("description", "readme", "license", "classifiers", "urls") if not project.get(key)]

    assert not missing, f"release metadata missing from pyproject: {missing}"


def test_the_development_status_classifier_matches_the_version() -> None:
    """An ``aN``/``bN`` version says pre-release; the classifier must say so too.

    These drift in opposite directions — the version moves every release, the
    classifier is written once and forgotten — leaving a "Production/Stable" badge
    on an alpha.
    """
    project = _project()
    status = [c for c in project["classifiers"] if c.startswith("Development Status ::")]
    assert len(status) == 1, f"expected exactly one Development Status classifier, got {status}"

    is_prerelease = "a" in project["version"] or "b" in project["version"] or "rc" in project["version"]
    expected = "3 - Alpha" if is_prerelease else "4 - Beta"

    assert expected in status[0], f"version {project['version']} does not match classifier {status[0]!r}"


def test_the_changelog_is_shipped_in_the_sdist() -> None:
    """`MANIFEST.in` must carry `CHANGELOG.md` — nothing else pulls it in.

    setuptools builds an sdist from what is *referenced*: `readme` brings README.md,
    `license-files` brings LICENSE, `packages.find` + `package-data` bring the package.
    A CHANGELOG is referenced by nothing, so it is silently absent — measured on this
    project's own sdist before `MANIFEST.in` existed.

    Asserted on the declaration rather than by building an sdist, for the same reason
    the package-data rules are: building one takes seconds and needs a clean tree, and
    the declaration is the thing that actually goes stale.
    """
    manifest = _REPO / "MANIFEST.in"
    assert manifest.exists(), "MANIFEST.in is missing; the sdist would ship no CHANGELOG"

    included = {
        line.split(maxsplit=1)[1].strip()
        for line in manifest.read_text().splitlines()
        if line.strip().startswith("include ")
    }
    missing = [name for name in ("CHANGELOG.md",) if name not in included]

    assert not missing, f"MANIFEST.in does not include: {missing}"


def test_every_docs_page_the_readme_links_is_shipped_in_the_sdist() -> None:
    """The README links the pages under ``docs/`` on GitHub; the sdist carries them too, so a reader who has only the
    sdist still has them. `MANIFEST.in` must cover every linked page."""
    readme = (_REPO / "README.md").read_text(encoding="utf-8")
    linked = sorted(set(re.findall(r"/blob/main/(docs/[\w./-]+\.md)", readme)))
    assert linked and all((_REPO / page).is_file() for page in linked)
    rules = [line.split() for line in (_REPO / "MANIFEST.in").read_text().splitlines() if line and line[0] != "#"]
    shipped = {str(path.relative_to(_REPO)) for rule in rules if rule[0] == "include" for path in _REPO.glob(rule[1])}
    for rule in rules:
        if rule[0] == "recursive-include":
            shipped |= {str(p.relative_to(_REPO)) for pattern in rule[2:] for p in (_REPO / rule[1]).rglob(pattern)}
    assert [page for page in linked if page not in shipped] == []


def test_every_ops_module_declaring_a_configurable_is_an_entry_point() -> None:
    """Confluid finds a short name (``!class:DrawView``) only through the modules the entry points import."""
    with _PYPROJECT.open("rb") as fh:
        listed = set(tomllib.load(fh)["project"]["entry-points"]["confluid.configurables"].values())
    declaring = [
        f"recordstream.ops.{path.stem}"
        for path in sorted((_REPO / "recordstream" / "ops").glob("*.py"))
        if path.stem != "__init__" and "@configurable" in path.read_text(encoding="utf-8")
    ]
    assert "recordstream.ops.view" in declaring
    assert [module for module in declaring if module not in listed] == []
