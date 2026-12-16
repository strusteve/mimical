import os
import sys

sys.path.insert(0, os.path.abspath(".."))

project = "Mimical"
author = "Struan Stevenson"
copyright = "2026, Struan Stevenson"
release = "0.11.0"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.mathjax",
]

autodoc_member_order = "bysource"
autosummary_generate = True
templates_path = ["_templates"]
autodoc_default_options = {"undoc-members": False}
napoleon_numpy_docstring = True
napoleon_google_docstring = False

html_theme = "sphinx_rtd_theme"
html_title = "Mimical"
