# Copyright 2026 All authors of TrajDL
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
"""Pin the license-header normalizer contract of _audit/add_license.py.

Two duties of the tool are load-bearing for the tree-wide normalization wave
and are guarded here: the short license variant must be rewritten to the full
Apache-2.0 block while keeping each file's own copyright year, and ``--check``
must report the plan without touching a single byte.  The add path is checked
for the shebang contract (shebang stays line 1, exactly one blank line between
header and remainder) and for honouring an explicit year/author, so a re-run of
the tool over the whole tree can be pinned as a no-op.
"""

import datetime
import importlib.util
import os
from pathlib import Path

import pytest

REPO = Path(os.environ.get("TRAJDL_REPO_ROOT") or Path(__file__).resolve().parents[2])

CHECKER = Path(__file__).resolve().parent / "_audit" / "add_license.py"

# The 4-line short variant found in 35 files before the normalization wave.
SHORT_VARIANT = (
    "# Copyright 2024 All authors of TrajDL\n"
    "#\n"
    "# Licensed under the Apache License, Version 2.0, with the same licensing as\n"
    "# the TrajDL project.\n"
)

# The full Apache-2.0 block the short variant must be rewritten to, rendered
# with the fixture's own year.  Spelled out literally so the assertion pins the
# bytes instead of trusting the module's own template.
FULL_PY_2024 = (
    "# Copyright 2024 All authors of TrajDL\n"
    "#\n"
    '# Licensed under the Apache License, Version 2.0 (the "License");\n'
    "# you may not use this file except in compliance with the License.\n"
    "# You may obtain a copy of the License at\n"
    "#\n"
    "#    http://www.apache.org/licenses/LICENSE-2.0\n"
    "#\n"
    "# Unless required by applicable law or agreed to in writing, software\n"
    '# distributed under the License is distributed on an "AS IS" BASIS,\n'
    "# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.\n"
    "# See the License for the specific language governing permissions and\n"
    "# limitations under the License.\n"
)

# Short variant followed by a body (blank line + one statement), as found in
# the tree before the wave.
SHORT_WITH_BODY = SHORT_VARIANT + "\nimport os\n"


@pytest.fixture(scope="module")
def add_license():
    spec = importlib.util.spec_from_file_location("add_license", CHECKER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_short_variant_normalized_keeps_own_year(tmp_path, add_license):
    f = tmp_path / "a.py"
    f.write_text(SHORT_WITH_BODY, encoding="utf-8")
    action = add_license.normalize_file(str(f), "py")
    assert action == "short->full"
    # Byte-exact: the full block with the file's own year, then the untouched
    # body -- exactly one blank line between header and body.
    assert f.read_text(encoding="utf-8") == FULL_PY_2024 + "\nimport os\n"
    assert add_license.normalize_file(str(f), "py") is None  # idempotent


def test_short_variant_replacement_is_byte_exact(tmp_path, add_license):
    """Regression: the replaced region must consume its line terminator.

    Slicing the remainder at ``match.end()`` (which points *at* the fourth
    line's "\n") duplicated that newline and yielded a spurious blank line:
    "...limitations under the License.\\n\\n\\nimport os\\n".
    """
    f = tmp_path / "a.py"
    f.write_text(SHORT_WITH_BODY, encoding="utf-8")
    before = f.read_text(encoding="utf-8")
    assert add_license.normalize_file(str(f), "py") == "short->full"
    after = f.read_text(encoding="utf-8")
    assert after == FULL_PY_2024 + "\n" + before[len(SHORT_VARIANT) + 1 :]
    assert "\n\n\n" not in after
    assert after.count("\n\n") == 1


def test_shebang_stays_first_line(tmp_path, add_license):
    f = tmp_path / "s.py"
    f.write_text('#!/usr/bin/env python3\n"""doc"""\n', encoding="utf-8")
    assert add_license.normalize_file(str(f), "py") == "add"
    lines = f.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "#!/usr/bin/env python3"
    # header follows the shebang, separated from the remainder by blank line
    assert lines[1].startswith("# Copyright ")
    assert lines[13] == "# limitations under the License."
    assert lines[14] == ""
    assert lines[15] == '"""doc"""'


def test_third_party_header_untouched(tmp_path, add_license):
    f = tmp_path / "v.py"
    src = "# Copyright (c) 2023, Albert Gu, Tri Dao.\nimport torch\n"
    f.write_text(src, encoding="utf-8")
    assert add_license.normalize_file(str(f), "py") is None
    assert f.read_text(encoding="utf-8") == src


def test_plan_does_not_write(tmp_path, add_license):
    f = tmp_path / "a.py"
    f.write_text(SHORT_VARIANT + "\nimport os\n", encoding="utf-8")
    before = f.read_bytes()
    entries = add_license.plan(str(tmp_path), set(), "2026", "All authors of TrajDL")
    assert entries == [(str(f), "short->full")]
    assert f.read_bytes() == before


def test_plan_is_empty_after_normalize(tmp_path, add_license):
    f = tmp_path / "a.py"
    f.write_text(SHORT_VARIANT + "\nimport os\n", encoding="utf-8")
    assert add_license.normalize_file(str(f), "py", "2026") == "short->full"
    assert add_license.plan(str(tmp_path), set(), "2026", "All authors of TrajDL") == []


def test_plan_excludes_by_relative_component_not_substring(tmp_path, add_license):
    """Regression: exclusion must not be a substring match on the absolute path.

    A checkout under a directory whose name merely *contains* an excluded name
    (here ``myfixtures`` contains ``fixtures``) used to make every root look
    excluded, so ``plan`` returned ``[]`` and the ratchet passed over an
    unnormalized tree.
    """
    repo = tmp_path / "myfixtures" / "repo"
    repo.mkdir(parents=True)
    f = repo / "a.py"
    f.write_text("import os\n", encoding="utf-8")
    assert add_license.plan(str(repo), {"fixtures"}, "2026", "X") == [(str(f), "add")]


def test_plan_excludes_real_fixtures_component_depth_wise(tmp_path, add_license):
    """An actual ``fixtures/`` component is excluded; a sibling package is not."""
    (tmp_path / "fixtures").mkdir()
    (tmp_path / "fixtures" / "sample.py").write_text("import os\n", encoding="utf-8")
    (tmp_path / "pkg").mkdir()
    keep = tmp_path / "pkg" / "mod.py"
    keep.write_text("import os\n", encoding="utf-8")
    assert add_license.plan(str(tmp_path), {"fixtures"}, "2026", "X") == [
        (str(keep), "add")
    ]


def test_empty_file_gets_block_without_trailing_blank_line(add_license):
    """Regression: the empty-file add path must not append a separation newline.

    The block already ends with one, so ``block + "\\n"`` left a trailing blank
    line (``...\\n\\n``) that ``black --check`` rejects.
    """
    text = add_license._renormalized_text(
        "", "py", "add", "2026", "All authors of TrajDL"
    )
    block = add_license._license_block("py", "2026", "All authors of TrajDL")
    assert text == block
    assert text.endswith("\n")
    assert not text.endswith("\n\n")


def test_add_uses_given_year_and_author(tmp_path, add_license):
    f = tmp_path / "plain.py"
    f.write_text("import os\n", encoding="utf-8")
    assert add_license.normalize_file(str(f), "py", "2025", "X") == "add"
    text = f.read_text(encoding="utf-8")
    assert text.startswith(
        "# Copyright 2025 X\n#\n"
        '# Licensed under the Apache License, Version 2.0 (the "License");\n'
    )
    assert text.endswith("import os\n")


def test_plan_contract_and_main_usage_exit(tmp_path, add_license):
    short = tmp_path / "s.py"
    short.write_text(SHORT_VARIANT + "\nimport os\n", encoding="utf-8")
    bare = tmp_path / "b.rs"
    bare.write_text("fn main() {}\n", encoding="utf-8")

    entries = add_license.plan(str(tmp_path), set(), "2026", "All authors of TrajDL")
    assert entries == [(str(bare), "add"), (str(short), "short->full")]

    assert add_license.normalize_file(str(short), "py", "2026") == "short->full"
    assert add_license.normalize_file(str(bare), "rs", "2026") == "add"
    assert add_license.plan(str(tmp_path), set(), "2026", "All authors of TrajDL") == []

    # main() must not silently accept unknown arguments.
    assert add_license.main(["--bogus"]) == 2


def test_unreadable_file_is_skipped_but_reported(tmp_path, add_license, capsys):
    f = tmp_path / "bin.py"
    f.write_bytes(b"import os\n\xff\xfe not utf-8\n")

    assert add_license.plan(str(tmp_path), set(), "2026", "X") == []
    assert add_license.normalize_file(str(f), "py", "2026") is None
    assert f.read_bytes() == b"import os\n\xff\xfe not utf-8\n"  # not rewritten

    out, err = capsys.readouterr()
    assert out == ""  # stdout stays clean for the plan
    assert "warning:" in err
    assert str(f) in err
    assert "UnicodeDecodeError" in err


def test_main_exit_codes_with_chdir(tmp_path, add_license, monkeypatch):
    monkeypatch.chdir(tmp_path)
    f = tmp_path / "a.py"
    f.write_text("import os\n", encoding="utf-8")
    original = f.read_bytes()

    # --check on a tree with pending work: exit 1, nothing written.
    assert add_license.main(["--check"]) == 1
    assert f.read_bytes() == original

    # default mode: writes, exits 0.
    assert add_license.main([]) == 0
    assert f.read_bytes() != original

    # normalized tree: --check is a no-op gate that exits 0.
    assert add_license.main(["--check"]) == 0


def test_repo_headers_are_normalized(add_license):
    """The whole tree must be a no-op for the normalizer.

    This ratchet is what keeps the one-time normalization wave from decaying.
    ``plan`` only flags a file that carries the 4-line short variant, or that
    has none of ``Copyright`` / ``License`` / ``Apache`` / ``MIT`` in its first
    1500 bytes; a file with any such marker (even a third-party header) is
    accepted as licensed.  Anything it does flag fails here with its path.
    """
    assert (
        add_license.plan(
            str(REPO),
            add_license.EXCLUDED_FOLDERS,
            str(datetime.date.today().year),
            "All authors of TrajDL",
        )
        == []
    )
