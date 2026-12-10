# Copyright 2024 All authors of TrajDL
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html


# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.
#

import os
import re
import sys
from importlib.util import find_spec

import toml
from sphinx.application import Sphinx

sys.path.insert(0, os.path.abspath("."))

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

pyproject = toml.load("../pyproject.toml")

project = "TrajDL"
copyright = "2024, All authors of TrajDL"
author = ", ".join(author["name"] for author in pyproject["project"]["authors"])
release = pyproject["project"]["version"]

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

nb_execution_timeout = 3600

extensions = [
    "sphinx_markdown_tables",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    # Docstrings across the package follow the numpy convention; parsing
    # them with plain docutils misparses the ``Parameters``/``Returns``
    # sections (docutils ERROR: Unexpected indentation), so napoleon
    # converts them to reStructuredText first.
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "myst_nb",
    "sphinx_design",
    "sphinx_copybutton",
]

myst_enable_extensions = ["colon_fence", "dollarmath", "deflist"]
nb_execution_mode = "cache"
# A failed notebook must fail the docs build: otherwise Sphinx can emit a
# warning, finish "successfully", and we would publish error pages.
nb_execution_allow_errors = False
nb_execution_raise_on_error = True
nb_execution_show_tb = True
myst_dmath_allow_labels = True

# -- autodoc configuration ---------------------------------------------------

# The documentation environment (dependency group ``docs``) intentionally
# contains no heavy runtime dependencies, so importing ``trajdl`` for real
# would fail on the first third-party import.  Mock whichever of those optional
# and ML dependencies (down to the third-party module level only) is not
# installed, so that autodoc can still import and document the ``trajdl``
# package itself, including modules that rely on the optional
# ``mamba_ssm``/``causal_conv1d`` kernels.  In an environment that does have
# them -- the one the documentation is usually written and previewed in --
# nothing is mocked and autodoc sees the real signatures.
_POSSIBLY_MOCKED = [
    "causal_conv1d",
    "einops",
    "gensim",
    "lightning",
    "mamba_ssm",
    "mmh3",
    "numpy",
    "orjson",
    "pandas",
    "polars",
    "pyarrow",
    "pyproj",
    "rdp",
    "sklearn",
    "torch",
    "tqdm",
    "triton",
]


def _not_installed(names: list[str]) -> list[str]:
    """Return the ``names`` this environment cannot import."""
    missing = []
    for name in names:
        try:  # does not execute the module, only looks for it
            installed = find_spec(name.split(".", 1)[0]) is not None
        except (ImportError, ValueError):  # a broken installation is missing
            installed = False
        if not installed:
            missing.append(name)
    return missing


autodoc_mock_imports = _not_installed(_POSSIBLY_MOCKED)

# Napoleon renders a numpy-style ``Attributes`` section as ``.. attribute::``
# directives and a ``Methods`` section as ``.. py:method::`` directives.  Those
# directives describe the very same members that autodoc documents from the
# class itself, so every attribute and method of such a class ends up
# registered (and rendered) twice -- the second copy without a usable anchor.
# The fix is to let autodoc be the only one describing members: attribute
# sections become the plain ``:ivar:`` fields below (what numpydoc does), and
# ``Methods`` is declared a custom section, which renders it as the rubric and
# definition list the docstring already spells out.
napoleon_use_ivar = True
napoleon_custom_sections = ["Methods"]


# The module autodoc is working on, as announced by its autodoc events.  The
# autodoc-skip-member event only carries the bare member name, so the module a
# member is documented in has to be remembered to tell a definition from a
# re-export.  A module announces itself before its members are filtered, and a
# document is read by one worker at a time, so this holds for parallel builds.
_documenting: list[str] = []


def _note_documented_module(app, what, name, obj, options, lines) -> None:
    """Record the module whose members autodoc is about to filter."""
    del app, obj, options, lines
    if what in {"module", "package"}:
        _documenting.clear()
        _documenting.append(name)


def _skip_reexported_member(app, what, name, obj, skip, options):
    """Skip members that only pass through a package ``__init__``.

    The apidoc run of the Makefile generates a page for every package as well
    as for every module, and autodoc documents the names a package re-exports
    through ``__all__`` too, pointing them at the module the object really is
    defined in.  Every re-exported object is therefore described on its own
    module page *and* on each package above it, which makes the python domain
    report the description of the one and only canonical target as a
    duplicate.  Nothing is taken out of the documentation by this: objects
    defined by the package itself -- the handful that do define something in
    ``__init__.py`` -- are kept, private names are kept because the module
    they come from does not document them, and everything else stays on the
    page of the module that defines it.

    ``what`` names the kind of the *container* a member is taken from, so this
    only fires for module level members, the only ones that can be re-exports.
    """
    del app, options, skip
    if what not in {"module", "package"} or not _documenting:
        return None
    if name.startswith('_'):
        # A private name is not documented on the module page it comes from
        # (apidoc does not pass :private-members:), so this is the only page
        # that would show it.
        return None
    defining_module = getattr(obj, "__module__", None)
    if not defining_module or "." not in defining_module:
        return None  # not a placed Python object: variables, builtins, ...
    if not defining_module.startswith(f'{_documenting[0]}.'):
        return None  # not ours: objects coming from a dependency
    return True if defining_module != _documenting[0] else None


# Several docstrings annotate a parameter with its shape instead of its type,
# e.g. ``src: (batch_size, input_size)`` in trajdl/algorithms/t2vec.py.  When
# napoleon turns that line into ``:type src: (batch_size, input_size)``, Sphinx
# 9 evaluates the value as a type expression and looks the identifiers in it up
# as python objects -- and ``batch_size`` is an attribute of some two dozen
# configuration and sample classes, so the lookup is ambiguous:
# "more than one target matched for cross-reference 'batch_size'".  The page
# renders the shape exactly as written either way; only the futile lookup is
# silenced, and only for python cross references rather than for references in
# general, which is why this names the ``ref.python`` warning instead of a
# broader category.
suppress_warnings = ["ref.python"]

source_suffix = {".rst": "restructuredtext", ".ipynb": "myst-nb"}

templates_path = ["_templates"]
# ``BUILDDIR`` (see docs/Makefile) lives inside the source directory, so the
# generated files (in particular the executed notebooks written under
# ``build/jupyter_execute``) must never be collected again as sources on
# incremental builds.
exclude_patterns = ["build", ".venv"]

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = "sphinx_book_theme"
html_static_path = ["_static"]
html_logo = "_static/images/wide-logo.svg"
html_favicon = "_static/images/favicon.ico"

html_theme_options = {
    "logo": {
        "alt_text": "TrajDL documentation - Home",
    },
    "github_url": "https://github.com/Spatial-Temporal-Data-Mining/TrajDL",
    "repository_url": "https://github.com/Spatial-Temporal-Data-Mining/TrajDL",
    "repository_branch": "main",
    "path_to_docs": "docs",
    "show_navbar_depth": 1,
    "use_edit_page_button": True,
    "use_repository_button": True,
    "use_download_button": True,
    "navigation_with_keys": False,
}


# -- Docstring sanitizing ----------------------------------------------------
# The docstrings under ``python/trajdl`` are rendered by autodoc straight into
# reStructuredText.  A number of them contain plain-prose constructs that
# docutils misparses and reports as ``Unexpected indentation`` /
# ``Inline strong start-string without end-string`` / ``Unknown target name``.
# Because the library sources must not be touched from the documentation
# build, the offending *markup* (and only the markup) is normalised here, so
# that the visible text of every docstring stays exactly as written.
#
# Two passes are needed, because the reStructuredText that docutils finally
# sees is produced by napoleon in between:
#
# * a structural pass, connected before napoleon, which fixes the indentation
#   and the missing blank lines around block lists of the *original* docstring;
# * an inline pass, connected after napoleon, which fixes inline markup of the
#   *converted* text -- running it earlier would escape the ``**kwargs``
#   parameter names of numpy sections before napoleon has parsed them.

_LIST_ITEM = re.compile(r"^(\s*)(?:[-+]|\d{1,2}[.)])\s+(?=\S)")
_LITERAL = re.compile(r"``[^`\n]*``")
_PUNCT = set("!\"#$%&'(),.:;<=>?@[\\]^_{|}~")
_CJK = "".join(
    (
        "　-〿",  # CJK punctuation
        "぀-ヿ",  # Japanese syllabaries
        "㐀-䶿",  # CJK ext A
        "一-鿿",  # CJK unified ideographs
        "豈-﫿",  # CJK compatibility ideographs
        "︰-ﾏ",  # half/full-width forms
        "가-힯",  # Hangul syllables
    )
)
# An inline markup run that runs directly into a CJK character.
_CJK_BOUNDARY = re.compile(rf"(?<=[^\s`*_\\])([`*]+)(?=[{_CJK}])")
# A bare ``word_`` -- an rst implicit hyperlink reference.
_IMPLICIT_REF = re.compile(
    r"(?<![\w`_\x00\\])([A-Za-z0-9_]+)_(?![ ]*:)(?=(?:[\s.,;:!?)\]}>'\"]|$))"
)
# Directives whose body may legitimately hold a list without a blank line.
_LIST_CONTAINERS = {
    "",
    "attention",
    "caution",
    "danger",
    "deprecated",
    "error",
    "hint",
    "important",
    "note",
    "seealso",
    "tip",
    "todo",
    "versionadded",
    "versionchanged",
    "warning",
}


def _indent_of(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _is_directive(line: str) -> bool:
    stripped = line.strip()
    return stripped.startswith("..") and stripped.rstrip().endswith("::")


def _directive_name(line: str) -> str:
    stripped = line.strip().lstrip(".").strip()
    return stripped[: -2].strip().lower() if stripped.endswith("::") else ""


def _is_underline(line: str) -> bool:
    """Whether ``line`` is the underline of a section title (``-----``)."""
    stripped = line.strip()
    return len(stripped) >= 2 and stripped[0] in "-=~^\"'#*+_:. `|" and set(stripped) <= {
        stripped[0]
    }


def _dedent_uniform(lines: list[str]) -> list[str]:
    """Drop the common leading indentation of the whole docstring.

    Napoleon only unindents the sections it recognises; a docstring whose
    summary itself is indented keeps that indentation in the converted text
    and docutils then reports the first unindented line as a dedent error.
    """
    body = [ln for ln in lines if ln.strip()]
    if not body:
        return lines
    smallest = min(_indent_of(ln) for ln in body)
    if smallest == 0:
        return lines
    return [ln[smallest:] if ln.strip() else ln for ln in lines]


def _ensure_list_separation(lines: list[str]) -> list[str]:
    """Insert the blank lines docutils requires around block lists.

    Docstrings frequently start a bullet/enumerated list on the line right
    below a paragraph (``... steps:\n1. ...``) or end an item block with a
    dedented paragraph; both are misparsed as block quotes and raise
    ``Unexpected indentation`` docutils ERRORs inside autodoc directives.
    Inserting blank lines changes no visible content.
    """
    out: list[str] = []
    prev_indent = -1
    prev_was_text = False
    list_indent = -1  # indent of an open simple bullet list, -1 = none
    for line in lines:
        if not line.strip():
            prev_indent, prev_was_text, list_indent = -1, False, -1
            out.append(line)
            continue
        match = _LIST_ITEM.match(line)
        if match:
            indent = _indent_of(line)
            is_bullet = line.strip()[0] in "-+"
            if prev_was_text and prev_indent == indent:
                out.append("")
                list_indent = -1
            elif list_indent >= 0 and indent != list_indent:
                out.append("")
                list_indent = -1
            list_indent = indent if is_bullet else -1
            out.append(line)
            prev_indent, prev_was_text = indent, False
            continue
        if _is_directive(line):
            out.append(line)
            prev_indent = _indent_of(line)
            prev_was_text = _directive_name(line) not in _LIST_CONTAINERS
            list_indent = -1
            continue
        indent = _indent_of(line)
        if list_indent >= 0:
            if indent <= list_indent:
                out.append("")
                list_indent = -1
            elif prev_was_text and indent < prev_indent:
                # Wrapped continuation line of a list item, indented one space
                # short of the item body: docutils ends the list there with
                # "Bullet list ends without a blank line".  Aligning it with
                # the continuation line above keeps it inside the same item.
                line = " " * prev_indent + line.lstrip(" ")
                indent = prev_indent
        out.append(line)
        prev_indent, prev_was_text = indent, True
    return out


_DEFINITION_TERM = re.compile(r"(?!:)(?P<term>[^\s:][^:]*?):\s+\S")


def _separate_definition_terms(lines: list[str]) -> list[str]:
    r"""Separate ``name: description`` blocks from the paragraph above them.

    Docstrings that list parameters in plain prose (``first_step: bool,
    optional`` followed by an indented default) are misparsed: the term line
    is swallowed by the preceding paragraph, and the indented block below it
    raises ``Unexpected indentation``.  Separating the term from the
    paragraph by a blank line lets docutils read it as the definition list
    the author meant; no character of the text itself is touched.
    """
    out: list[str] = []
    for i, line in enumerate(lines):
        following = next((_indent_of(n) for n in lines[i + 1 :] if n.strip()), None)
        if (
            out
            and out[-1].strip()
            and not _is_directive(line)
            and not _is_underline(line)
            and not _is_underline(out[-1])
            and not _LIST_ITEM.match(line)
            and _indent_of(line) == _indent_of(out[-1])
            and _DEFINITION_TERM.match(line.lstrip(" "))
            and not out[-1].rstrip().endswith("::")
            and following is not None
            and following > _indent_of(line)
        ):
            out.append("")
        out.append(line)
    return out


def _paragraphs(lines: list[str]) -> list[list[int]]:
    """Group the indexes of ``lines`` into blank-line separated blocks."""
    blocks: list[list[int]] = []
    current: list[int] = []
    for i, line in enumerate(lines):
        if line.strip():
            current.append(i)
        elif current:
            blocks.append(current)
            current = []
    if current:
        blocks.append(current)
    return blocks


def _unpaired_tokens(text: str, positions: list[int], width: int) -> list[int]:
    """Return the markup tokens of ``text`` that docutils cannot pair.

    Tokens are paired greedily from left to right, the same way the docutils
    inline parser does, and a pair requires a non-empty body that is neither
    preceded nor followed by whitespace.
    """

    def valid_body(start: int, end: int) -> bool:
        after = text[start + width : start + width + 1]
        before = text[end - 1 : end]
        return (
            text[start + width : end].strip() != ""
            and after != ""
            and not after.isspace()
            and before != ""
            and not before.isspace()
        )

    unpaired: list[int] = []
    i = 0
    while i < len(positions):
        start = positions[i]
        for j in range(i + 1, len(positions)):
            if valid_body(start, positions[j]):
                i = j + 1
                break
        else:
            unpaired.append(start)
            i += 1
    return unpaired


def _fix_inline_markup(lines: list[str]) -> list[str]:
    """Escape unpaired ``**`` / ``*`` inline markup start-strings.

    Text such as ``model.encode(**result)`` or ``2 * window_size`` produces
    ``Inline strong/emphasis start-string without end-string`` warnings; the
    offending marker is backslash-escaped so that it renders literally.
    Paired markup and ``literal`` spans are left untouched.
    """
    masked = [_LITERAL.sub(lambda m: "\x00" * len(m.group(0)), line) for line in lines]
    escapes: set[tuple[int, int, int]] = set()  # (line index, column, width)
    for block in _paragraphs(masked):
        text = "\n".join(masked[i] for i in block)
        line_starts = []
        offset = 0
        for i in block:
            line_starts.append((offset, i))
            offset += len(masked[i]) + 1

        def locate(pos: int) -> tuple[int, int]:
            for off, i in line_starts:
                if off <= pos < off + len(masked[i]):
                    return i, pos - off
            return block[-1], 0

        strong = [m.start() for m in re.finditer(r"\*\*", text)]
        for pos in _unpaired_tokens(text, strong, 2):
            escapes.add(locate(pos) + (2,))

        stars = [m.start() for m in re.finditer(r"(?<!\*)\*(?!\*)", text)]
        for pos in _unpaired_tokens(text, stars, 1):
            prev_ch = text[pos - 1 : pos]
            next_ch = text[pos + 1 : pos + 2]
            # Only markers docutils would treat as a start-string can warn.
            if (not prev_ch or prev_ch.isspace() or prev_ch in _PUNCT) and (
                next_ch and not next_ch.isspace()
            ):
                escapes.add(locate(pos) + (1,))

    if not escapes:
        return lines
    result = list(lines)
    by_line: dict[int, list[tuple[int, int]]] = {}
    for line_i, col, width in escapes:
        by_line.setdefault(line_i, []).append((col, width))
    for line_i, cols in by_line.items():
        line = result[line_i]
        for col, width in sorted(cols, reverse=True):
            line = line[:col] + "\\" + line[col : col + width] + line[col + width :]
        result[line_i] = line
    return result


def _escape_implicit_references(lines: list[str]) -> list[str]:
    r"""Escape bare ``word_`` implicit hyperlink references.

    A word with a trailing underscore is an rst hyperlink reference, but the
    package defines no hyperlink targets, so every such reference is
    guaranteed to fail with ``Unknown target name``.  Escaping the first
    character keeps the visible text identical.
    """
    out = []
    for line in lines:
        # Leave directives and lines with explicit markup to docutils.
        if line.lstrip().startswith("..") or "`" in line:
            out.append(line)
            continue
        out.append(_IMPLICIT_REF.sub(r"\\\1_", line))
    return out


def _insert_cjk_markup_breaks(lines: list[str]) -> list[str]:
    r"""Add ``\ `` after inline markup runs adjacent to CJK characters.

    docutils >= 0.22 recognises inline markup at word boundaries only, so a
    start-string followed directly by a CJK character (as in the Chinese
    docstrings: ```code`（...）``) warns "start-string without end-string".
    The documented remedy is forcing the boundary with ``\ `` (backslash and
    space), which docutils removes from the rendered text, so the visible
    content is unchanged.
    """
    return [
        line if line.lstrip().startswith(".. ") else _CJK_BOUNDARY.sub(r"\1\\ ", line)
        for line in lines
    ]


# The dataloader hooks of PyTorch Lightning's ``DataHooks`` -- inherited
# without a docstring override by every TrajDL DataModule / Classifier that
# autodoc documents -- carry cross-references into the *Lightning*
# documentation: the sentence "For more information about multiple
# dataloaders, see this :ref:`section <multiple-dataloaders>`." names a label
# that only exists in Lightning's own docs build (here: "label undefined"
# ref.ref warnings), and the ``:paramref:`` role is registered by Lightning's
# own sphinx extension (here: "Unknown interpreted text role" errors).
# Defining fake labels would advertise links that lead nowhere and the
# library sources must not be touched from the docs build, so exactly these
# two boilerplate markers are neutralised before rendering: the sentence that
# points at the foreign label is dropped in full, and ``:paramref:`X`` becomes
# the inline literal ``X`` so the visible text still reads as written.  The
# match is a plain string match on the Lightning boilerplate, so any docstring
# without these markers -- every docstring TrajDL writes itself -- is passed
# through byte-identical.
_PL_MULTIPLE_DATALOADERS = "For more information about multiple dataloaders"
_PL_PARAMREF = re.compile(r":paramref:`([^`]+)`")


def _neutralize_pl_dataloader_docstrings(app: Sphinx, what, name, obj, options, lines) -> None:
    """Strip the Lightning-only ``:ref:`` sentence and ``:paramref:`` roles."""
    del app, what, name, obj, options
    if all(
        _PL_MULTIPLE_DATALOADERS not in line and ":paramref:" not in line
        for line in lines
    ):
        return
    fixed = [
        line
        for line in lines
        if _PL_MULTIPLE_DATALOADERS not in line
    ]
    fixed = [_PL_PARAMREF.sub(r"``\1``", line) for line in fixed]
    if fixed != list(lines):
        lines[:] = fixed


# ``LightningModule.configure_optimizers`` carries doctest examples in the
# ``.. testcode::`` directive of the ``sphinx.ext.doctest`` extension.  The
# directive is executed-and-checked during a docs build; TrajDL does not
# enable that extension (the examples are Lightning's own and are not meant
# to run against this code base), so autodoc pages that document the method
# without overriding its docstring -- e.g.
# ``trajdl.algorithms.w2v.W2VTrainingFramework.configure_optimizers`` --
# would otherwise fail with the docutils ERROR "Unknown directive type
# 'testcode'".  Rewriting the directive line to ``.. code-block:: python``
# keeps every example's content byte-identical and changes only the wrapper,
# so the block renders as the syntax-highlighted code it always visually was.
# No docstring TrajDL writes itself contains the marker (grep-verified), so
# all other docstrings pass through byte-identical.
_PL_TESTCODE = re.compile(r"^(\s*)\.\. +testcode:: *$")


def _neutralize_pl_testcode_directives(app: Sphinx, what, name, obj, options, lines) -> None:
    """Render Lightning's ``.. testcode::`` examples as plain code blocks."""
    del app, what, name, obj, options
    fixed = [_PL_TESTCODE.sub(r"\1.. code-block:: python", line) for line in lines]
    if fixed != list(lines):
        lines[:] = fixed


def _sanitize_structure(app: Sphinx, what, name, obj, options, lines) -> None:
    """Fix block structure before napoleon converts the docstring."""
    del app, what, name, obj, options
    fixed = _separate_definition_terms(_ensure_list_separation(_dedent_uniform(list(lines))))
    if fixed != list(lines):
        lines[:] = fixed


def _sanitize_inline(app: Sphinx, what, name, obj, options, lines) -> None:
    """Fix inline markup after napoleon converted the docstring."""
    del app, what, name, obj, options
    fixed = _insert_cjk_markup_breaks(
        _escape_implicit_references(_fix_inline_markup(list(lines)))
    )
    if fixed != list(lines):
        lines[:] = fixed


def _patch_autodoc_mock_pep604() -> None:
    """Teach autodoc's mock objects about PEP 604 unions (``Mock | None``).

    ``sphinx.ext.autodoc`` mock objects (used for ``autodoc_mock_imports``)
    do not implement ``__or__``/``__ror__``, so type annotations such as
    ``kdtree: KDTree | None = None`` — evaluated when the module is imported
    — abort autodoc's import with ``TypeError: unsupported operand type(s)
    for |``.  The annotations live in the library sources, which must stay
    untouched, so the operators are added to the mock object here (docs
    only).  Upstream Sphinx versions that grow native support are detected
    and skipped.
    """
    try:  # Sphinx >= 9
        from sphinx.ext.autodoc._dynamic import _mock as mock_module
    except ImportError:  # Sphinx < 9
        # NOTE: import_module, not from-import: the autodoc package exports
        # a ``mock()`` function that shadows the submodule of the same name,
        # so ``from sphinx.ext.autodoc import mock`` yields the function and
        # ``._MockObject`` below dies with an AttributeError.
        import importlib

        mock_module = importlib.import_module("sphinx.ext.autodoc.mock")

    mock_object = mock_module._MockObject
    if "__or__" in vars(mock_object):
        return  # upstream already supports PEP 604 unions

    def _mock_union(self, other):  # noqa: ANN001, ANN202
        return mock_module._make_subclass("Union", self.__display_name__, mock_object)()

    mock_object.__or__ = _mock_union
    mock_object.__ror__ = _mock_union


def setup(app: Sphinx):
    """Add functions to the Sphinx setup."""
    _patch_autodoc_mock_pep604()
    # Priority 100/900: autodoc-process-docstring handlers run in connection
    # order, napoleon is registered with the default priority 500.
    app.connect("autodoc-process-docstring", _note_documented_module, priority=50)
    app.connect("autodoc-process-docstring", _neutralize_pl_dataloader_docstrings, priority=50)
    app.connect("autodoc-process-docstring", _neutralize_pl_testcode_directives, priority=50)
    app.connect("autodoc-process-docstring", _sanitize_structure, priority=100)
    app.connect("autodoc-process-docstring", _sanitize_inline, priority=900)
    app.connect("autodoc-skip-member", _skip_reexported_member)
    from myst_parser._docs import (
        DirectiveDoc,
        DocutilsCliHelpDirective,
        MystAdmonitionDirective,
        MystConfigDirective,
        MystExampleDirective,
        MystLexer,
        MystToHTMLDirective,
        MystWarningsDirective,
        NumberSections,
        StripUnsupportedLatex,
    )

    app.add_directive("myst-config", MystConfigDirective)
    app.add_directive("docutils-cli-help", DocutilsCliHelpDirective)
    app.add_directive("doc-directive", DirectiveDoc)
    app.add_directive("myst-warnings", MystWarningsDirective)
    app.add_directive("myst-example", MystExampleDirective)
    app.add_directive("myst-admonitions", MystAdmonitionDirective)
    app.add_directive("myst-to-html", MystToHTMLDirective)
    app.add_post_transform(StripUnsupportedLatex)
    app.add_post_transform(NumberSections)
    app.add_lexer("myst", MystLexer)
