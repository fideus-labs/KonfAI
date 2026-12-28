# Copyright (c) 2026 Fideus Labs LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

"""Packaging and public-API surface: clean imports (with and without optional deps),
error-type message formatting, and wheel package discovery."""

import json
import os
import subprocess
import sys
import sysconfig
import tarfile
import tomllib
import zipfile
from pathlib import Path

import konfai
import pytest
from konfai.utils.errors import ConfigError, KonfAIError, TransformError
from setuptools import find_namespace_packages

_REPO_ROOT = Path(__file__).resolve().parents[2]


def test_konfai_utils_config_imports_without_simpleitk() -> None:
    """konfai.utils.config must be importable even if SimpleITK is absent."""
    script = """
import builtins

real_import = builtins.__import__

def import_without_simpleitk(name, *args, **kwargs):
    if name == "SimpleITK":
        raise ImportError("SimpleITK unavailable")
    return real_import(name, *args, **kwargs)

builtins.__import__ = import_without_simpleitk
import konfai.utils.config
"""
    subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, text=True)


def test_transform_imports_without_simpleitk() -> None:
    """Modules using SimpleITK guard it at point-of-use, so import must succeed without it."""
    script = """
import builtins

real_import = builtins.__import__

def import_without_simpleitk(name, *args, **kwargs):
    if name == "SimpleITK":
        raise ImportError("SimpleITK unavailable")
    return real_import(name, *args, **kwargs)

builtins.__import__ = import_without_simpleitk
import konfai.data.transform
import konfai.utils.ITK

assert konfai.data.transform.sitk is None
try:
    konfai.utils.ITK._require_simpleitk()
except Exception as exc:
    assert "pip install konfai[itk]" in str(exc), str(exc)
else:
    raise AssertionError("_require_simpleitk must raise without SimpleITK")
"""
    subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, text=True)


# --------------------------------------------------------------------------- #
# Package-level import contracts and public API surface.
# --------------------------------------------------------------------------- #
def test_package_importable() -> None:
    import konfai

    assert isinstance(konfai.__version__, str)
    assert konfai.__version__


def test_config_module_importable() -> None:
    from konfai.utils.config import Config, apply_config, config  # noqa: F401


def test_errors_module_importable() -> None:
    from konfai.utils.errors import ConfigError, KonfAIError, TrainerError

    assert issubclass(KonfAIError, Exception)
    assert issubclass(ConfigError, Exception)
    assert issubclass(TrainerError, Exception)


def test_local_vram_query_requires_monitoring_dependency(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "pynvml", None)  # an import of it now raises ImportError

    monkeypatch.setitem(sys.modules, "pynvml", None)  # what an install without nvidia-ml-py imports

    with pytest.raises(KonfAIError, match="nvidia-ml-py"):
        konfai.get_vram([0])


def test_import_konfai_leaves_the_monitoring_libraries_to_their_use() -> None:
    """``konfai --help`` imports the package: psutil and pynvml load only when get_ram/get_vram run."""
    script = "import sys, konfai.main; print(sorted({'psutil', 'pynvml'} & set(sys.modules)))"
    completed = subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, text=True)
    assert completed.stdout.strip() == "[]"


def test_itk_helper_requires_simpleitk(monkeypatch: pytest.MonkeyPatch) -> None:
    import konfai.utils.ITK as itk_module

    monkeypatch.setattr(itk_module, "sitk", None)

    with pytest.raises(TransformError, match="SimpleITK"):
        itk_module.read_displacement_field("missing.mha")


def test_a_dataset_read_as_an_image_or_a_transform_requires_simpleitk(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from konfai.utils.dataset import Dataset, sitk_file
    from konfai.utils.errors import DatasetManagerError
    from konfai.utils.ome_zarr import read_ome_zarr_affine

    monkeypatch.setattr(sitk_file, "sitk", None)  # an install with konfai[hdf5] alone

    dataset = Dataset(tmp_path / "Cases", "h5")
    for read in (dataset.read_image, dataset.read_transform):
        with pytest.raises(DatasetManagerError, match=r"konfai\[itk\]"):
            read("ct", "CASE_000")
    with pytest.raises(DatasetManagerError, match=r"konfai\[itk\]"):
        read_ome_zarr_affine(tmp_path / "affine.zarr")


def test_main_module_importable() -> None:
    import konfai.main

    assert callable(konfai.main.main)


# --------------------------------------------------------------------------- #
# KonfAI error types format their messages correctly.
# --------------------------------------------------------------------------- #
def test_named_error_formats_with_type_prefix() -> None:
    error = ConfigError("bad value")

    assert "[Config]" in str(error)
    assert "bad value" in str(error)


def test_named_error_with_multiple_messages_uses_arrow() -> None:
    error = ConfigError("bad value", "expected int", "got str")

    assert "→" in str(error)


def test_konfai_error_without_args_returns_empty_bracket() -> None:
    error = KonfAIError()

    result = str(error)
    assert "[Error]" in result
    assert result


# --------------------------------------------------------------------------- #
# The konfai wheel must not bundle sibling hyphenated packages.
# --------------------------------------------------------------------------- #
def _packages_find_config() -> dict:
    pyproject = tomllib.loads((_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return pyproject["tool"]["setuptools"]["packages"]["find"]


def test_the_declared_torch_and_numpy_floors_cover_what_the_code_reads() -> None:
    """A uint16 store reaches ``torch.from_numpy`` and ``torch.uint16`` is named where a label map's sign
    is read (torch 2.3); a run's checkpoint is packaged under ``torch.serialization.safe_globals`` (torch
    2.5) with ``np._core`` and ``np.dtypes`` types (numpy 2.0). Without these floors pip is free to resolve
    an older release and the run fails on a missing attribute instead of at install time."""
    pyproject = tomllib.loads((_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    for name, needed in (("torch", (2, 5)), ("numpy", (2,))):
        requirement = next(dep for dep in pyproject["project"]["dependencies"] if dep.startswith(name))
        floor = requirement.removeprefix(f"{name}>=").split(",")[0]
        assert floor != requirement, f"no lower bound on {name}: {requirement!r}"
        assert tuple(int(part) for part in floor.split(".")) >= needed


def test_wheel_excludes_sibling_packages_but_keeps_namespace_subpackages() -> None:
    config = _packages_find_config()
    packages = find_namespace_packages(where=str(_REPO_ROOT), include=config["include"], exclude=config["exclude"])

    # A bare "konfai*" glob matches the sibling konfai-apps tree;
    # "konfai.*" (with the dot) never matches a hyphenated sibling directory.
    assert not any("-" in p.split(".")[0] for p in packages)
    assert not any(p.startswith("konfai-apps") for p in packages)

    # Namespace subpackages (no __init__.py) must still ship, or model loading breaks.
    assert "konfai" in packages
    assert "konfai.data" in packages
    assert "konfai.models.python.segmentation" in packages


def test_konfai_models_have_no_init_and_need_namespace_discovery() -> None:
    # Guards the reason find_packages (namespaces=false) is wrong here: konfai/models is a PEP 420
    # namespace package, so switching discovery off would silently drop the whole model zoo.
    if not (_REPO_ROOT / "konfai" / "models").is_dir():
        pytest.skip("konfai/models not present")
    assert not (_REPO_ROOT / "konfai" / "models" / "__init__.py").exists()


# --------------------------------------------------------------------------- #
# The built wheel ships the PEP 420 model zoo, the YAML catalog, and nothing else.
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def built_wheel(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One wheel built from the source tree, shared by the tests that inspect and install it; or the
    one a CI job already built, named by ``KONFAI_WHEEL`` (a path or a directory holding one)."""
    prebuilt = os.environ.get("KONFAI_WHEEL")
    if prebuilt:
        candidate = Path(prebuilt)
        wheels = [candidate] if candidate.is_file() else sorted(candidate.glob("konfai-*.whl"))
        assert len(wheels) == 1, f"KONFAI_WHEEL={prebuilt!r} names {len(wheels)} wheel(s)"
        return wheels[0]
    pytest.importorskip("build")
    # --no-isolation builds offline, so every declared build requirement must be importable.
    pytest.importorskip("setuptools")
    pytest.importorskip("wheel")
    pytest.importorskip("setuptools_scm")

    outdir = tmp_path_factory.mktemp("wheel")
    result = subprocess.run(
        [sys.executable, "-m", "build", "--wheel", "--no-isolation", "--outdir", str(outdir)],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, f"wheel build failed:\n{result.stdout}\n{result.stderr}"
    wheels = list(outdir.glob("*.whl"))
    assert len(wheels) == 1, wheels
    return wheels[0]


@pytest.mark.slow
def test_wheel_ships_model_zoo_and_catalog(built_wheel: Path) -> None:
    """Inspect the built wheel: an editable install hides PEP 420 and package-data
    breakage, so only the built artifact proves the packaging contract."""
    with zipfile.ZipFile(built_wheel) as archive:
        names = set(archive.namelist())

    # Expected contents derive from the source tree, so a catalog addition never fails this test.
    models = _REPO_ROOT / "konfai" / "models"
    expected_python = {p.relative_to(_REPO_ROOT).as_posix() for p in (models / "python").rglob("*.py")}
    expected_yaml = {p.relative_to(_REPO_ROOT).as_posix() for p in (models / "yaml").glob("*.yml")}
    assert expected_python and expected_yaml

    missing_python = sorted(expected_python - names)
    assert not missing_python, f"models/python files missing from the wheel: {missing_python}"
    missing_yaml = sorted(expected_yaml - names)
    assert not missing_yaml, f"catalog .yml files missing from the wheel: {missing_yaml}"

    # PEP 561: without the marker every downstream type checker treats konfai as untyped.
    assert "konfai/py.typed" in names, "py.typed missing from the wheel"

    forbidden_top_level = {
        "apps",
        "konfai-apps",
        "konfai_apps",
        "konfai-mcp",
        "konfai_mcp",
        "konfai-studio",
        "konfai_studio",
        "konfai-scout",
        "konfai_scout",
    }
    leaked = sorted(n for n in names if n.split("/", 1)[0] in forbidden_top_level)
    assert not leaked, f"sibling package leaked into the wheel: {leaked[:5]}"

    # konfai/models and konfai/models/python are PEP 420 namespace packages; a generated
    # __init__.py in the wheel would mean package discovery regressed.
    assert "konfai/models/__init__.py" not in names
    assert "konfai/models/python/__init__.py" not in names


def _venv_binary(venv_dir: Path, name: str) -> Path:
    """The path of an executable inside a venv, on either layout."""
    if os.name == "nt":
        return venv_dir / "Scripts" / f"{name}.exe"
    return venv_dir / "bin" / name


@pytest.mark.slow
def test_the_installed_wheel_imports_the_model_zoo_and_runs_the_cli(built_wheel: Path, tmp_path: Path) -> None:
    """Install the wheel NON-editable and use it: an archive holding the files does not prove the
    installed distribution imports them. ``konfai.models.python`` is a PEP 420 namespace package,
    the catalog is package-data and ``konfai`` is a console script, and an editable install resolves
    all three through the source tree whatever the wheel contains (AGENTS.md 7d).

    The venv is built without the host's packages, so ``konfai`` can only come from the wheel; the
    runtime dependencies are appended to its ``sys.path`` through a ``.pth`` file, which adds the
    path without running the host's own ``.pth`` files -- one of which installs the editable
    ``konfai`` finder that would shadow the installed package.
    """
    venv_dir = tmp_path / "venv"
    subprocess.run([sys.executable, "-m", "venv", str(venv_dir)], check=True, capture_output=True, timeout=300)
    python = _venv_binary(venv_dir, "python")
    # PYTHONPATH, and the working directory both python -c and the CLI put on sys.path, would offer
    # the source tree in front of the installed package: the very thing this test exists to bypass.
    # tmp_path holds only the venv, so nothing there answers to "konfai".
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}

    installed = subprocess.run(
        [str(python), "-m", "pip", "install", "--no-deps", "--no-index", str(built_wheel)],
        capture_output=True,
        text=True,
        timeout=600,
        env=env,
    )
    assert installed.returncode == 0, f"wheel install failed:\n{installed.stdout}\n{installed.stderr}"

    site_packages = subprocess.run(
        [str(python), "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
        env=env,
        cwd=tmp_path,
    ).stdout.strip()
    (Path(site_packages) / "_runtime_dependencies.pth").write_text(
        f"{sysconfig.get_paths()['purelib']}\n", encoding="utf-8"
    )

    probe = """
import json, sys
from pathlib import Path
import konfai, konfai.models.python

prefix = Path(sys.prefix).resolve()
package = Path(konfai.__file__).resolve().parent
assert package.is_relative_to(prefix), f"konfai resolved outside the venv: {package}"
zoo = [Path(entry).resolve() for entry in konfai.models.python.__path__]
assert zoo and all(entry.is_relative_to(prefix) for entry in zoo), zoo
print(json.dumps(sorted(path.name for path in (package / "models" / "yaml").glob("*.yml"))))
"""
    result = subprocess.run(
        [str(python), "-c", probe], capture_output=True, text=True, timeout=300, env=env, cwd=tmp_path
    )
    assert result.returncode == 0, f"the installed package does not import:\n{result.stdout}\n{result.stderr}"
    catalog = json.loads(result.stdout.strip().splitlines()[-1])
    assert catalog == sorted(path.name for path in (_REPO_ROOT / "konfai" / "models" / "yaml").glob("*.yml"))

    cli = _venv_binary(venv_dir, "konfai")
    assert cli.exists(), f"the wheel installs no 'konfai' console script: {sorted(cli.parent.iterdir())}"
    version = subprocess.run(
        [str(cli), "--version"],
        capture_output=True,
        text=True,
        timeout=300,
        env=env,
        cwd=tmp_path,
    )
    assert version.returncode == 0, f"konfai --version failed:\n{version.stdout}\n{version.stderr}"
    # The wheel's file name carries the version its metadata was built with: the CLI reading the same
    # one proves it reports the installed distribution and not another konfai on the path.
    assert version.stdout.strip() == built_wheel.name.split("-")[1]


_SIBLING_SETUPS = (
    "konfai-apps/setup.py",
    "konfai-mcp/setup.py",
    "konfai-studio/setup.py",
    "konfai-scout/setup.py",
    "apps/impact_reg/setup.py",
    "apps/impact_seg/setup.py",
    "apps/impact_synth/setup.py",
    "apps/mrsegmentator/setup.py",
    "apps/totalsegmentator/setup.py",
)


def test_the_dependency_self_check_names_only_what_an_install_carries(monkeypatch) -> None:
    """``assert_konfai_install`` is what SlicerKonfAI runs to decide an install is sound, so every
    name in ``_KONFAI_DEPS`` must be one konfai or konfai-apps actually declares. It listed three
    optional extras, so a correct ``pip install konfai-apps`` failed the check and Slicer opened its
    "installed but not functional" dialog on a first run that had nothing wrong with it."""
    import importlib.util
    import runpy
    import sys
    import types

    import setuptools
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    root = Path(konfai.__file__).resolve().parents[1]
    pyproject = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    declared = {Requirement(spec).name for spec in pyproject["dependencies"]}

    # konfai-apps/setup.py reads its version from setuptools_scm, which the dev extra does not carry.
    # Only the names matter here, so a stub keeps the check running instead of skipping where it runs.
    if importlib.util.find_spec("setuptools_scm") is None:
        stub = types.ModuleType("setuptools_scm")
        stub.get_version = lambda **kwargs: "0.0.0"  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "setuptools_scm", stub)
    captured: dict = {}
    monkeypatch.setattr(setuptools, "setup", lambda **kwargs: captured.update(kwargs))
    runpy.run_path(str(root / "konfai-apps" / "setup.py"), run_name="__main__")
    for spec in captured["install_requires"]:
        requirement = Requirement(spec)
        declared.add(requirement.name)
        # konfai[monitoring] carries the extra's own packages into a konfai-apps install.
        for extra in requirement.extras:
            declared.update(Requirement(e).name for e in pyproject["optional-dependencies"][extra])

    known = {canonicalize_name(name) for name in declared}
    undeclared = sorted(name for name in konfai._KONFAI_DEPS if canonicalize_name(name) not in known)
    assert not undeclared, (
        f"the self-check demands {undeclared}, which no package declares: either drop them "
        "from _KONFAI_DEPS or declare the extra that carries them"
    )


@pytest.mark.parametrize("setup_py", _SIBLING_SETUPS)
def test_sibling_pins_resolve_against_the_core_of_this_tree(setup_py: str, monkeypatch) -> None:
    """A sibling's own scm version is, from a working tree, a ``.dev`` version no installed core
    carries. The pin must admit the core this tree installs: exact at a tag, the closest release or
    newer from a tree."""
    import importlib.metadata
    import runpy

    pytest.importorskip("setuptools_scm")
    import setuptools
    from packaging.requirements import Requirement

    captured: dict = {}
    monkeypatch.setattr(setuptools, "setup", lambda **kwargs: captured.update(kwargs))
    runpy.run_path(str(Path(konfai.__file__).resolve().parents[1] / setup_py), run_name="__main__")
    requirements = [Requirement(spec) for spec in captured["install_requires"]]
    siblings = [r for r in requirements if r.name in ("konfai", "konfai-apps", "konfai-mcp")]
    assert siblings, captured["install_requires"]
    core = importlib.metadata.version("konfai")
    for requirement in siblings:
        operators = {s.operator for s in requirement.specifier}
        assert operators in ({"=="}, {">="}), requirement
        if requirement.name == "konfai":
            assert requirement.specifier.contains(core, prereleases=True), f"{requirement} against the core {core}"


@pytest.mark.skipif(sys.platform == "win32", reason="the image entrypoint is a POSIX shell script")
@pytest.mark.parametrize(
    ("argv", "runs"),
    [
        ([], "konfai --help"),
        (["TRAIN", "-c", "Config.yml"], "konfai TRAIN -c Config.yml"),
        (["--version"], "konfai --version"),
        (["konfai-apps", "infer"], "konfai-apps infer"),
        (["python", "-c", "print(1)"], "python -c print(1)"),
    ],
)
def test_the_docker_entrypoint_runs_a_program_as_given_and_konfai_arguments_through_konfai(
    tmp_path: Path, argv: list[str], runs: str
) -> None:
    """docker/README.md checks CUDA with ``docker run ... python -c ...``: a program the image carries
    runs as given, and anything else is handed to ``konfai``."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for program in ("konfai", "konfai-apps", "python"):
        stub = bin_dir / program
        stub.write_text(f'#!/bin/sh\necho "{program} $*"\n', encoding="utf-8")
        stub.chmod(0o755)
    result = subprocess.run(
        ["sh", str(_REPO_ROOT / "docker" / "entrypoint.sh"), *argv],
        env={"PATH": f"{bin_dir}{os.pathsep}/usr/bin{os.pathsep}/bin"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert (result.returncode, result.stdout.strip()) == (0, runs), result.stderr


@pytest.mark.parametrize("setup_py", _SIBLING_SETUPS)
def test_every_package_ships_the_notice(setup_py: str) -> None:
    package = (_REPO_ROOT / setup_py).parent
    assert (package / "NOTICE").read_bytes() == (_REPO_ROOT / "NOTICE").read_bytes()
    project = tomllib.loads((package / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert "NOTICE" in project["license-files"]


_SPDX_SUFFIXES = (".py", ".ts", ".tsx", ".js", ".css", ".html", ".sh")


def test_every_source_file_carries_the_spdx_header() -> None:
    try:
        listing = subprocess.run(
            ["git", "ls-files", *(f"*{suffix}" for suffix in _SPDX_SUFFIXES)],
            cwd=_REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    missing = [
        name
        for name in listing.stdout.splitlines()
        if "SPDX-License-Identifier: Apache-2.0" not in (_REPO_ROOT / name).read_text(encoding="utf-8")[:2000]
    ]
    assert not missing, missing


@pytest.mark.slow
def test_the_sdist_carries_the_konfai_package_and_what_builds_it(tmp_path: Path) -> None:
    """The published sdist was the whole monorepo (9.5 MB: the sibling packages, the docs, the
    tooling); it carries the package, and a wheel built from it ships what the tree's does."""
    pytest.importorskip("build")
    pytest.importorskip("setuptools_scm")
    built = subprocess.run(
        [sys.executable, "-m", "build", "--sdist", "--no-isolation", "--outdir", str(tmp_path)],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert built.returncode == 0, built.stdout + built.stderr
    (sdist,) = tmp_path.glob("konfai-*.tar.gz")
    with tarfile.open(sdist) as archive:
        top = {Path(name).parts[1] for name in archive.getnames() if len(Path(name).parts) > 1}
        members = archive.getnames()
    allowed = {"konfai", "konfai.egg-info", "pyproject.toml", "setup.cfg", "PKG-INFO", "README.md", "LICENSE", "NOTICE"}
    assert top <= allowed | {"CHANGELOG.md", "MANIFEST.in", ".gitignore"}, sorted(top - allowed)
    assert any("/konfai/models/yaml/UNet.yml" in name for name in members)
    assert any("/konfai/models/python/segmentation/" in name for name in members)
