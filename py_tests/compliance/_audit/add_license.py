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
"""License-header normalizer for the TrajDL tree.

Three header shapes coexist in the repository: the full Apache-2.0 block, a
4-line short variant ("...with the same licensing as / the TrajDL project."),
and no header at all.  ``normalize_file`` rewrites the short variant to the
full block *keeping each file's own copyright year* (owner policy: the year
marks provenance, so it must not be re-stamped), and stamps the full block onto
headerless files (after a shebang, if any).  ``plan`` computes the same
decisions without writing, so ``--check`` can be used as a no-op gate after the
tree-wide normalization wave.
"""

import datetime
import os
import re
import sys

# Apache License 2.0 版权声明模板
license_text = """# Copyright [年份] [你的名字或组织名称]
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
"""

# Rust 版本的版权声明模板
rust_license_text = """// Copyright [年份] [你的名字或组织名称]
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//    http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
"""

# 需要处理的文件扩展名
file_extensions = [".py", ".rs"]

DEFAULT_AUTHOR = "All authors of TrajDL"

# Comment glyph per file style; also the key set accepted by normalize_file.
GLYPHS = {"py": "#", "rs": "//"}

# Exclusion scope for the tree-wide walk:
#   _vendor          -- byte-preserving copies of third-party sources; their
#                       attribution belongs in NOTICE (Apache-2.0 §4(d)), and
#                       prepending our header would misstate the copyright holder
#   author_src       -- unlicensed upstream research code kept for parity
#                       reference; we must not stamp a license we cannot grant
#   target           -- Rust build artifacts (contains target/debug, not sources)
#   fixtures         -- teeth-test inputs whose exact text shape is asserted
#   dev/tmp          -- untracked scratch space of the dev tooling
#   .superpowers     -- agent working notes, not part of the shipped tree
#   .venv / .git     -- local environment and VCS internals
EXCLUDED_FOLDERS = {
    ".venv",
    ".git",
    "_vendor",
    "author_src",
    "target",
    "fixtures",
    "dev/tmp",
    ".superpowers",
}

# The short license variant, exactly four lines, with the copyright year
# captured: rendering the full block from the captured year keeps each file's
# own provenance year.  Built per comment style so a `//` file can never match
# a `#` pattern (and vice versa).
_SHORT_VARIANT_RES = {
    style: re.compile(
        rf"{re.escape(glyph)} Copyright (\d{{4}}) All authors of TrajDL\n"
        rf"{re.escape(glyph)}\n"
        rf"{re.escape(glyph)} Licensed under the Apache License, Version 2\.0,"
        rf" with the same licensing as\n"
        rf"{re.escape(glyph)} the TrajDL project\."
    )
    for style, glyph in GLYPHS.items()
}

# Loose "already licensed" predicate, identical to the one the compliance
# checker uses (check_compliance.py scans the first 1500 bytes).
_LICENSE_MARKER_RE = re.compile(r"Copyright|License|Apache|MIT")


def _has_license_marker(text):
    return bool(_LICENSE_MARKER_RE.search(text[:1500]))


def _license_block(style, year, author):
    """Render the full block for `style`; the result ends with a newline."""
    template = license_text if style == "py" else rust_license_text
    return template.replace("[年份]", year).replace("[你的名字或组织名称]", author)


def _action_for_text(text, style):
    """Single decision function shared by the write and the plan paths."""
    if _SHORT_VARIANT_RES[style].search(text):
        return "short->full"
    if _has_license_marker(text):
        return None
    return "add"


def _renormalized_text(text, style, action, year, author):
    if action == "short->full":
        match = _SHORT_VARIANT_RES[style].search(text)
        block = _license_block(style, match.group(1), author)
        # Replace exactly the four matched lines and their line terminator (the
        # pattern stops at the final "." of the fourth line, so `match.end()`
        # points at the "\n" that ends it).  Consuming that terminator makes
        # the block's own trailing newline take its place, so the bytes after
        # the header -- including the blank line that follows it -- are
        # untouched and no extra blank line is introduced.
        return text[: match.start()] + block + text[match.end() + 1 :]

    resolved_year = year if year is not None else str(datetime.date.today().year)
    block = _license_block(style, resolved_year, author)
    if text.startswith("#!"):
        # A shebang must stay line 1; the block goes right after it with one
        # blank line before the original remainder.
        first, newline, rest = text.partition("\n")
        if not newline:
            return first + "\n" + block + "\n"
        return first + "\n" + block + "\n" + rest
    if not text:
        # An empty file gets the block alone: the block already ends with a
        # newline, so appending the separation newline would leave a trailing
        # blank line (black rejects it).
        return block
    return block + "\n" + text


def _detect(path, style, year, author):
    """Return ``(action, new_text)`` for `path`, or None when no change is due.

    Pure read: never writes, so ``plan`` and ``normalize_file`` cannot disagree.
    An unreadable or undecodable file is reported as "no change" rather than
    crashing the walk, but the skip is announced on stderr so it stays visible
    (stdout carries only the plan, which `--check` consumers may parse).
    """
    try:
        with open(path, "r", encoding="utf-8") as file:
            text = file.read()
    except (OSError, UnicodeDecodeError) as exc:
        print(f"warning: skipping {path}: {type(exc).__name__}: {exc}", file=sys.stderr)
        return None
    action = _action_for_text(text, style)
    if action is None:
        return None
    return action, _renormalized_text(text, style, action, year, author)


def normalize_file(
    path: str, style: str, year: str | None = None, author: str = DEFAULT_AUTHOR
) -> str | None:
    """Normalize one file's header; return the action or None if unchanged."""
    if style not in GLYPHS:
        raise ValueError(
            f"unsupported style {style!r}, expected one of {sorted(GLYPHS)}"
        )
    decision = _detect(path, style, year, author)
    if decision is None:
        return None
    action, new_text = decision
    with open(path, "w", encoding="utf-8") as file:
        file.write(new_text)
    return action


def _excluded_component_seqs(excluded_folders):
    """Normalize excluded folder names into tuples of path components.

    An entry may be multi-component (``dev/tmp``); splitting it once up front
    keeps the per-path check a plain component comparison.
    """
    seqs = set()
    for folder in excluded_folders:
        parts = tuple(part for part in folder.split("/") if part)
        if parts:
            seqs.add(parts)
    return seqs


def _is_excluded_path(path, directory, excluded_seqs):
    """True when `path`'s path relative to `directory` contains an excluded run.

    Matching is on path *components of the relative path*, never on substrings
    of the absolute path: a checkout living under e.g. ``.../target/...`` (or a
    directory merely named ``myfixtures``) must not make the whole tree look
    excluded and silence the plan.
    """
    rel = os.path.relpath(path, directory)
    if rel == os.curdir:
        return False
    parts = tuple(rel.split(os.sep))
    for seq in excluded_seqs:
        width = len(seq)
        for start in range(len(parts) - width + 1):
            if parts[start : start + width] == seq:
                return True
    return False


def plan(
    directory: str, excluded_folders: set[str], year: str, author: str
) -> list[tuple[str, str]]:
    """Dry-run the normalization of `directory`; returns sorted (path, action)."""
    entries = []
    excluded_seqs = _excluded_component_seqs(excluded_folders)
    for root, dirs, files in os.walk(directory):
        # Prune excluded subtrees in place so heavy directories (`.venv`,
        # `.git`, `target`, ...) are never descended into. The per-root check
        # below is kept too, so the set of files considered is unchanged from
        # the unpruned walk.
        dirs[:] = [
            d
            for d in dirs
            if not _is_excluded_path(os.path.join(root, d), directory, excluded_seqs)
        ]
        if _is_excluded_path(root, directory, excluded_seqs):
            continue
        for file in files:
            if file.endswith(".py"):
                style = "py"
            elif file.endswith(".rs"):
                style = "rs"
            else:
                continue
            path = os.path.join(root, file)
            decision = _detect(path, style, year, author)
            if decision is None:
                continue
            entries.append((path, decision[0]))
    return sorted(entries)


USAGE = "usage: add_license.py [--check]"


def main(argv: list[str]) -> int:
    check = False
    for arg in argv:
        if arg == "--check":
            check = True
        else:
            print(USAGE)
            return 2

    year = str(datetime.date.today().year)
    author = DEFAULT_AUTHOR
    entries = plan(".", EXCLUDED_FOLDERS, year, author)
    for path, action in entries:
        if not check:
            style = "py" if path.endswith(".py") else "rs"
            normalize_file(path, style, year, author)
        print(f"{action} {path}")
    if check and entries:
        return 1
    return 0


def add_license_to_file(file_path, license):
    with open(file_path, "r", encoding="utf-8") as file:
        content = file.read()

    # Skip any file that already carries a copyright/license notice. Uses the
    # same loose predicate as the compliance checker (check_compliance.py scans
    # the first 1500 bytes for Copyright|License|Apache|MIT). The previous
    # strict `content.startswith(license)` check missed third-party headers
    # (e.g. vendored files under _vendor/, "Copyright (c) 2023, Albert Gu,
    # Tri Dao.") and headers stamped with a different year (template year was
    # hardcoded), so a single `dev.sh` run prepended a duplicate
    # "Copyright <template-year> All authors of TrajDL" header onto 80+
    # tracked files -- including misattribution on third-party sources.
    if _has_license_marker(content):
        print(f"License already exists in {file_path}")
        return

    with open(file_path, "w", encoding="utf-8") as file:
        file.write(license + "\n" + content)
    print(f"Added license to {file_path}")


def skip_folder(path, excluded_folders):
    for excluded_folder in excluded_folders:
        if excluded_folder in path:
            return True
    return False


def add_license_to_directory(directory, excluded_folders, year, author):
    # 替换模板中的占位符
    formatted_license_py = license_text.replace("[年份]", year).replace(
        "[你的名字或组织名称]", author
    )
    formatted_license_rust = rust_license_text.replace("[年份]", year).replace(
        "[你的名字或组织名称]", author
    )

    for root, _, files in os.walk(directory):
        if skip_folder(root, excluded_folders):
            continue
        for file in files:
            file_path = os.path.join(root, file)
            if file.endswith(".py"):
                add_license_to_file(file_path, formatted_license_py)
            elif file.endswith(".rs"):
                add_license_to_file(file_path, formatted_license_rust)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
