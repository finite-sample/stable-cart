"""Sphinx configuration — fleet standard via py-canon."""

from py_canon.sphinx import configure

configure(globals())

# scikit-learn generates this method with links to its own glossary and guide.
autodoc_default_options = {"exclude-members": "set_score_request"}
