# Copyright (c) 2026 Valentin Boussot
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

import importlib
import os
import sys
from datetime import datetime

from sphinx import addnodes
from sphinx.pycode import ModuleAnalyzer

sys.path.insert(0, os.path.abspath("../../"))  # to access konfai/
sys.path.insert(0, os.path.abspath("../../konfai-apps"))  # standalone konfai_apps package

project = "KonfAI"
author = "Valentin Boussot"
copyright = f"2025-{datetime.now().year}, Valentin Boussot and Fideus Labs LLC"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "sphinx_autodoc_typehints",
    "myst_parser",
    "sphinx_copybutton",
    "sphinx_togglebutton",
    "sphinx_tabs.tabs",
]

templates_path = ["_templates"]
# site/design/ is the KonfAI identity the landing page serves: its fonts.css, fonts/ and tokens.css land in _static/.
html_static_path = ["_static", "../../site/design"]
exclude_patterns = ["_build", "build", "Thumbs.db", ".DS_Store"]

html_theme = "shibuya"
html_title = "KonfAI documentation"
html_favicon = os.path.abspath("../../logo.png")
# The site's self-hosted faces, then its --k-* tokens, which custom.css maps the theme onto.
# _templates/partials/webfonts.html replaces the theme's Google Fonts link.
html_css_files = ["fonts.css", "tokens.css", "custom.css"]

# The KonfAI logo is a full wordmark (mark + "KonfAI"). We use transparent-
# background versions of it derived from logo.png: the original mint art for the
# dark header, and a deep-teal recolor for the light header (mint is too light on
# white). shibuya runs pathto(src, 1), so paths are relative to the output root
# (include the _static/ prefix; depth is adjusted per page). The theme's
# duplicate "KonfAI" text label is hidden in custom.css.
html_theme_options = {
    "light_logo": "_static/konfai-logo-light.png",
    "dark_logo": "_static/konfai-logo-dark.png",
    # The radix scale nearest the site's sage; custom.css then sets every accent step shibuya reads from the tokens.
    "accent_color": "jade",
    # Dark by default, as the site; the switch in the bar still offers light.
    "color_mode": "dark",
    # The header names the sidebar's sections, so a reader sees the whole map from any page.
    "nav_links": [
        {"title": "Get started", "url": "overview"},
        {"title": "Configuration", "url": "config_guide/index"},
        {
            "title": "Guides",
            "children": [
                {"title": "Prepare a dataset", "url": "usage/making-data", "summary": "Resample, convert or combine"},
                {"title": "Register two images", "url": "usage/registration", "summary": "IMPACT-Reg presets"},
                {"title": "Large images", "url": "usage/large-images", "summary": "Images larger than memory"},
                {
                    "title": "Bring your own model",
                    "url": "usage/adopting-konfai",
                    "summary": "Your network, your loss, one command",
                },
                {"title": "Package an app", "url": "usage/packaging-apps", "summary": "Share a trained model"},
            ],
        },
        {
            "title": "Tools",
            "children": [
                {"title": "KonfAI Studio", "url": "usage/studio", "summary": "Run workflows from a chat"},
                {"title": "KonfAI Scout", "url": "usage/scout", "summary": "Find where a result is wrong"},
                {"title": "MCP server", "url": "usage/mcp", "summary": "Drive KonfAI from your AI assistant"},
            ],
        },
        {"title": "Examples", "url": "examples/index"},
        {
            "title": "Reference",
            "children": [
                {"title": "CLI reference", "url": "reference/cli", "summary": "Every command and option"},
                {"title": "Python API", "url": "usage/python-api", "summary": "The workflows as functions"},
                {"title": "Models", "url": "reference/components/models", "summary": "The catalogue of networks"},
                {"title": "Transforms", "url": "reference/components/transforms", "summary": "Every transform"},
                {"title": "Glossary", "url": "reference/glossary", "summary": "The words KonfAI uses"},
                {"title": "Troubleshooting", "url": "troubleshooting", "summary": "From a message to its fix"},
            ],
        },
        {"title": "KonfAI site", "url": "https://fideus-labs.github.io/KonfAI/", "external": True},
    ],
    "github_url": "https://github.com/fideus-labs/KonfAI",
}

myst_enable_extensions = [
    "deflist",
    "fieldlist",
    "colon_fence",
    "html_admonition",
    "html_image",
]
myst_heading_anchors = 3
suppress_warnings = [
    "sphinx_autodoc_typehints.local_function",
    # Whether a third-party guarded import resolves depends on the environment (torch's
    # tensorboard writer guards dateutil), so it must not fail a -W build.
    "sphinx_autodoc_typehints.guarded_import",
    # A class inheriting a third-party constructor (Included on ruamel's CommentedMap) shows annotations
    # that module never resolves (`Any` as a string): not a defect of these docs.
    "sphinx_autodoc_typehints.forward_reference",
    "intersphinx.external",
]

autodoc_default_options = {
    "members": True,
    "private-members": False,
    "show-inheritance": True,
}
autodoc_member_order = "bysource"
autosummary_generate = True
# SimpleITK is heavy; requests and huggingface_hub are konfai_apps' own dependencies, which the
# ReadTheDocs build (core + docs/requirements.txt only) does not install, while apps.rst autodocs
# konfai_apps from the source tree on sys.path.
autodoc_mock_imports = ["SimpleITK", "requests", "huggingface_hub"]

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "torch": ("https://pytorch.org/docs/stable/", None),
}

# ---------------------------------------------------------------------------
# llms.txt / llms-full.txt: plain-text copies of the pages used
# to author a config (quickstart, the config guides, the component catalog).
# Emitted into the HTML output root, so they publish at /llms.txt beside the
# site. llms.txt is the index; llms-full.txt concatenates the page sources.
# ---------------------------------------------------------------------------

_LLMS_BASE_URL = "https://konfai.readthedocs.io/en/latest"

#: (section, source file, published page) in reading order.
_LLMS_PAGES = [
    ("Getting started", "usage/apps.md", "usage/apps.html"),
    ("Getting started", "quickstart.rst", "quickstart.html"),
    ("Getting started", "getting-started/your-data.md", "getting-started/your-data.html"),
    ("Configuration", "config_guide/index.md", "config_guide/index.html"),
    ("Configuration", "config_guide/training.md", "config_guide/training.html"),
    ("Configuration", "config_guide/prediction.md", "config_guide/prediction.html"),
    ("Configuration", "config_guide/evaluation.md", "config_guide/evaluation.html"),
    ("Configuration", "config_guide/transform.md", "config_guide/transform.html"),
    ("Configuration", "config_guide/training-runs.md", "config_guide/training-runs.html"),
    ("Configuration", "config_guide/details.md", "config_guide/details.html"),
    ("Engine guides", "usage/making-data.md", "usage/making-data.html"),
    ("Engine guides", "usage/adopting-konfai.md", "usage/adopting-konfai.html"),
    ("Engine guides", "usage/custom-models.md", "usage/custom-models.html"),
    ("Engine guides", "usage/external-tools.md", "usage/external-tools.html"),
    ("Apps, Studio and MCP", "usage/registration.md", "usage/registration.html"),
    ("Apps, Studio and MCP", "usage/packaging-apps.md", "usage/packaging-apps.html"),
    ("Apps, Studio and MCP", "usage/studio.md", "usage/studio.html"),
    ("Apps, Studio and MCP", "usage/mcp.md", "usage/mcp.html"),
    ("Components", "reference/components/models.md", "reference/components/models.html"),
    ("Components", "reference/components/losses-metrics.md", "reference/components/losses-metrics.html"),
    ("Components", "reference/components/transforms.md", "reference/components/transforms.html"),
    ("Components", "reference/components/storage-backends.md", "reference/components/storage-backends.html"),
    ("Reference", "reference/cli.md", "reference/cli.html"),
    ("Reference", "reference/environment.md", "reference/environment.html"),
    ("Reference", "reference/app-bundle.md", "reference/app-bundle.html"),
]

_LLMS_HEADER = (
    "# KonfAI\n\n"
    "> KonfAI is a declarative deep-learning framework for medical imaging: a model, its data\n"
    "> pipeline, losses/metrics, and the whole train/predict/evaluate/transform workflow are\n"
    "> described in YAML and run by the `konfai` CLI. Configs are complete, reproducible records\n"
    "> of an experiment; compatible workflows read and write images in regions.\n"
)


def _write_llms_txt(app, exception):
    if exception is not None or app.builder.name != "html":
        return
    from pathlib import Path as _Path

    srcdir, outdir = _Path(app.srcdir), _Path(app.outdir)
    index_lines = [_LLMS_HEADER]
    full_parts = [_LLMS_HEADER]
    section = None
    for page_section, source, page in _LLMS_PAGES:
        source_path = srcdir / source
        if not source_path.exists():
            continue
        if page_section != section:
            section = page_section
            index_lines.append(f"\n## {section}\n")
        url = f"{_LLMS_BASE_URL}/{page}"
        index_lines.append(f"- [{source}]({url})")
        full_parts.append(f"\n\n---\nSource: {url}\n---\n\n{source_path.read_text(encoding='utf-8')}")
    index_lines.append(f"\n\nFull content: {_LLMS_BASE_URL}/llms-full.txt\n")
    (outdir / "llms.txt").write_text("\n".join(index_lines), encoding="utf-8")
    (outdir / "llms-full.txt").write_text("".join(full_parts), encoding="utf-8")


# ---------------------------------------------------------------------------
# Redirects for pages that were merged into others. The old URL keeps working:
# a stub at the old path forwards to the page that holds the content now.
# Add an entry here whenever a page moves.
# ---------------------------------------------------------------------------

_REDIRECTS = {
    "concepts/index.html": "config_guide/index.html",
    "concepts/configuration.html": "config_guide/index.html",
    "concepts/datasets.html": "config_guide/index.html#the-dataset-block",
    "concepts/execution-flow.html": "config_guide/index.html#four-files-four-commands",
    "concepts/streaming.html": "reference/streaming.html",
    "concepts/model-graph.html": "reference/components/models.html#model-graph-and-output-naming",
    "concepts/yaml-model-builder.html": "reference/components/models.html#declarative-yaml-model-graphs",
    "usage/index.html": "index.html",
    "usage/python-workflows.html": "usage/python-api.html",
    "usage/benchmarks.html": "development.html#reproduce-the-performance-numbers",
    "reference/index.html": "reference/cli.html",
    "reference/python-api.html": "usage/python-api.html#apps-the-konfai-apps-package",
    "reference/api/workflows.html": "usage/python-api.html#signatures",
    "reference/api/apps.html": "usage/python-api.html#app-signatures",
    "reference/api/configuration.html": "reference/api/index.html#configuration-api",
    "reference/api/data.html": "reference/api/index.html#data-api",
    "reference/api/models.html": "reference/api/index.html#models-api",
    "reference/api/extension-points.html": "usage/custom-models.html",
    "reference/components/index.html": "reference/components/models.html",
    "reference/components/augmentations.html": "reference/components/transforms.html#augmentations",
    "reference/components/schedulers.html": "reference/components/losses-metrics.html#schedulers",
    "ecosystem/index.html": "overview.html#the-parts",
    "examples/bring-your-model.html": "examples/index.html#bring-your-model",
    "examples/large-images.html": "examples/index.html#large-images",
}


def _write_redirects(app, exception):
    if exception is not None or app.builder.name != "html":
        return
    from pathlib import Path as _Path

    outdir = _Path(app.outdir)
    for old, new in _REDIRECTS.items():
        target, _, anchor = new.partition("#")
        href = os.path.relpath(target, os.path.dirname(old) or ".").replace(os.sep, "/")
        if anchor:
            href += "#" + anchor
        stub = outdir / old
        stub.parent.mkdir(parents=True, exist_ok=True)
        stub.write_text(
            '<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
            f'<meta http-equiv="refresh" content="0; url={href}">\n'
            f'<link rel="canonical" href="{_LLMS_BASE_URL}/{new}">\n'
            "<title>This page moved</title>\n</head>\n<body>\n"
            f'<p>This page moved to <a href="{href}">{new}</a>.</p>\n</body>\n</html>\n',
            encoding="utf-8",
        )


def _source_module(module, fullname):
    """The module viewcode shows ``fullname`` from, or None where it has no source to show: an inherited member
    documented on a subclass, a builtin."""
    try:
        defined = importlib.import_module(module)
        for name in fullname.split("."):
            defined = getattr(defined, name)
        source = getattr(defined, "__module__", None) or module
        analyzer = ModuleAnalyzer.for_module(source)
        analyzer.find_tags()
    except Exception:
        return None
    return source if fullname in analyzer.tags else None


def _anchor_viewcode_backlinks(app, doctree):
    """Give every description viewcode links to from a source page an anchor that link lands on.

    viewcode builds a ``[docs]`` link from the last page describing the object and the module the first description
    of that source file was written under: a page describing it with ``:no-index:``, or under a package re-exporting
    it, has no such anchor. Each description is put under the module defining its object and carries that id. One
    viewcode has no source for is taken off it: it gets no ``[source]`` link either way, and a builtin's module
    would be listed in the source index with no page behind it."""
    signatures = [node for node in doctree.findall(addnodes.desc_signature) if node.get("module")]
    anchors = {anchor for signature in signatures for anchor in signature["ids"]}
    for signature in signatures:
        fullname = signature.get("fullname")
        source = _source_module(signature["module"], fullname) if fullname else None
        if source is None:
            del signature["module"]
            continue
        signature["module"] = source
        if f"{source}.{fullname}" not in anchors:
            anchors.add(f"{source}.{fullname}")
            signature["ids"].append(f"{source}.{fullname}")


def _write_config_schemas(app, exception):
    """Publish each workflow config's JSON Schema at ``schema/<File>.schema.json``, for editors."""
    if exception is not None or app.builder.name != "html":
        return
    import json
    from pathlib import Path as _Path

    from konfai.config_schema import WORKFLOWS, config_schema

    directory = _Path(app.outdir) / "schema"
    directory.mkdir(exist_ok=True)
    for filename in WORKFLOWS:
        schema = json.dumps(config_schema(filename), separators=(",", ":"))
        (directory / f"{_Path(filename).stem}.schema.json").write_text(schema, encoding="utf-8")


def setup(app):
    app.connect("build-finished", _write_config_schemas)
    app.connect("build-finished", _write_llms_txt)
    app.connect("build-finished", _write_redirects)
    # Before viewcode's own doctree-read (priority 500), which reads the module this rewrites.
    app.connect("doctree-read", _anchor_viewcode_backlinks, priority=400)
