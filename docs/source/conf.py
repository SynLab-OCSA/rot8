# Configuration file for the Sphinx documentation builder.
import importlib.util
import sys
from pathlib import Path

# -- Path setup --------------------------------------------------------------
# docs/source/conf.py -> ../../src
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))


# -- Project information -----------------------------------------------------
project = "Rot8"
copyright = "2026, Andrea Pellegrini, Paolo Righi, Andrea Mazzanti, Michele Mancinelli"
author = "Andrea Pellegrini, Paolo Righi, Andrea Mazzanti, Michele Mancinelli"

# Version from the git tag (setuptools-scm), as installed by pip on Read the Docs
try:
    from importlib.metadata import version as _pkg_version

    release = _pkg_version("rot8")
except Exception:  # package not installed (plain sphinx-build from the source tree)
    release = "unknown"
version = release


# -- General configuration ---------------------------------------------------
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.mathjax",
    "myst_parser",
    "sphinx_rtd_theme",
    "sphinx_design",
    "sphinx_copybutton",
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

source_suffix = {
    ".rst": "restructuredtext",
    ".md": "markdown",
}

latex_engine = "lualatex"


# -- Options for HTML output -------------------------------------------------
html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]
html_logo = "_static/logo.png"
html_favicon = "_static/logo.png"


# -- MyST Parser configuration -----------------------------------------------
myst_enable_extensions = [
    "dollarmath",
    "amsmath",
    "colon_fence",
    "deflist",
    "substitution",
]
myst_heading_anchors = 3


# -- Autodoc -----------------------------------------------------------------
napoleon_google_docstring = True
napoleon_numpy_docstring = False
napoleon_include_init_with_doc = True
napoleon_use_ivar = True

autodoc_typehints = "description"
autodoc_member_order = "bysource"

# Heavy or optional back-ends: mocked only when they are not installed, so the
# API reference also builds in a light documentation environment.
_OPTIONAL = [
    "ensemble_analyzer",
    "enan_calculators",
    "aimnet",
    "fairchem",
    "mace",
    "tblite",
    "torch",
    "pyGSM",
    "ase",
    "scipy",
    "tabulate",
    "threadpoolctl",
]
autodoc_mock_imports = [m for m in _OPTIONAL if importlib.util.find_spec(m) is None]
