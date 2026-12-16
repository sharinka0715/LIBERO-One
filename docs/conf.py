"""Sphinx configuration for the LIBERO-One documentation site.

One config serves both languages. The language is selected by the source
directory being built, so the English and Chinese trees share every setting:

    sphinx-build -b html docs            _build/html/en
    sphinx-build -b html -c docs docs/zh _build/html/zh-cn

See docs/build.sh, which wraps both invocations.
"""

import os

# -- Project ----------------------------------------------------------------

project = "LIBERO-One"
author = "LIBERO-One contributors"
copyright = "2026, LIBERO-One contributors"

# The docs are versioned alongside the code; `version` feeds the switcher.
version = os.environ.get("LIBERO_ONE_DOC_VERSION", "latest")
release = version

# Set by build.sh for the Chinese tree.
language = os.environ.get("LIBERO_ONE_DOC_LANG", "en")

# -- General ----------------------------------------------------------------

extensions = [
    "myst_parser",        # the docs are authored in Markdown
    "sphinx_design",      # grid/card directives used on the landing page
    "sphinx_copybutton",  # copy button on code blocks
]

# Markdown extensions we rely on: ::: fences for admonitions, and
# dollarmath is off since none of the docs carry formulae.
myst_enable_extensions = ["colon_fence", "deflist", "linkify", "substitution"]
myst_heading_anchors = 3

templates_path = ["_templates"]
exclude_patterns = [
    "_build",
    "requirements.txt",
    "build.sh",
    # The Chinese tree is built separately with docs/zh as the source root.
    "zh/**",
]

# Cross-document links in the Markdown sources are written as `foo.md` so they
# also work when browsing the repository on GitHub. MyST resolves those to the
# built pages automatically.
source_suffix = {".md": "markdown", ".rst": "restructuredtext"}

# Keep the build honest: any broken cross-reference fails CI.
nitpicky = False

# -- HTML output ------------------------------------------------------------

html_theme = "pydata_sphinx_theme"
html_title = project
html_static_path = ["_static"]
html_css_files = ["css/custom.css"]
html_js_files = ["js/custom.js"]
html_show_sourcelink = False
html_copy_source = False

# The header is collapsed to zero height by custom.css; everything that would
# normally live there (brand, search, switchers, theme toggle, GitHub link) is
# injected into the primary sidebar by custom.js. That keeps the chrome to a
# single column, which reads better for a reference site this size.
html_theme_options = {
    "navbar_start": [],
    "navbar_center": [],
    "navbar_end": [],
    "navbar_persistent": [],
    "article_header_start": [],
    "article_header_end": [],
    "footer_start": [],
    "footer_center": [],
    "footer_end": [],
    # Only the page table of contents on the right.
    "secondary_sidebar_items": ["page-toc"],
    "show_prev_next": True,
    "show_nav_level": 1,
    "navigation_depth": 3,
    "collapse_navigation": False,
    "use_edit_page_button": False,
    "pygments_light_style": "friendly",
    "pygments_dark_style": "github-dark",
    # Version switcher. switcher.json lists every published version; when you
    # publish a new one, add it there rather than editing this file.
    # The switcher list sits at the site root, two levels above every page
    # (/<lang>/<version>/<page>). The URL is deliberately **relative**: an
    # absolute "/switcher.json" breaks whenever the site is served under a path
    # prefix, which is exactly what a reverse proxy or a local preview does.
    # Override with LIBERO_ONE_DOC_SWITCHER_URL if you publish it elsewhere.
    "switcher": {
        "json_url": os.environ.get(
            "LIBERO_ONE_DOC_SWITCHER_URL", "../../switcher.json"
        ),
        "version_match": version,
    },
    # The switcher is populated client-side; don't fail the build when the
    # JSON is not reachable from the build machine.
    "check_switcher": False,
}

html_sidebars = {
    "**": ["sidebar-brand", "search-field", "sidebar-tools", "sidebar-nav-full"],
}

html_context = {
    "default_mode": "light",
    # Consumed by custom.js to build the language switcher. Keep the labels in
    # their own language -- a reader looking for Chinese scans for 中文.
    "doc_languages": [
        {"code": "en", "label": "English", "path": "en"},
        {"code": "zh-cn", "label": "中文", "path": "zh-cn"},
    ],
    "doc_language": "zh-cn" if language.startswith("zh") else "en",
    "github_user": "sharinka0715",
    "github_repo": "LIBERO-One",
    "github_version": "main",
}
