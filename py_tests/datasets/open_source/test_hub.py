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

import os
import sys
from dataclasses import FrozenInstanceError

import pytest
from trajdl.datasets.open_source import hub
from trajdl.datasets.open_source.hasher import Hasher
from trajdl.datasets.open_source.hub import (
    HUGGINGFACE,
    MODELSCOPE,
    HubFile,
    build_download_error_message,
    download_hub_file,
    resolve_source,
)

HF_FILE = HubFile(
    repo_id="Davidham3/loc-gowalla_totalCheckins",
    filename="loc-gowalla_totalCheckins.txt.gz",
    revision="b150c4e69677f408b732c2412b7ce96f866e49b8",
)
MS_FILE = HubFile(
    repo_id="Davidham3/loc-gowalla_totalCheckins",
    filename="loc-gowalla_totalCheckins.txt.gz",
    revision="e706922d99d9b47760058a1b3939eb29f609b598",
)


def test_hubfile_is_frozen():
    with pytest.raises(FrozenInstanceError):
        HF_FILE.repo_id = "other/repo"


def test_resolve_source_explicit_overrides_env(monkeypatch):
    monkeypatch.setenv("TRAJDL_DATASET_SOURCE", "modelscope")
    assert resolve_source("huggingface") == "huggingface"


def test_resolve_source_from_env(monkeypatch):
    monkeypatch.setenv("TRAJDL_DATASET_SOURCE", "modelscope")
    assert resolve_source() == "modelscope"


def test_resolve_source_default(monkeypatch):
    monkeypatch.delenv("TRAJDL_DATASET_SOURCE", raising=False)
    assert resolve_source() == "huggingface"


def test_resolve_source_invalid():
    with pytest.raises(ValueError, match="Invalid dataset source"):
        resolve_source("oss")


def test_download_hub_file_hf(tmp_path, monkeypatch):
    src = tmp_path / "downloaded.bin"
    src.write_bytes(b"hello")
    target = tmp_path / "placed.bin"
    captured = {}

    def fake_download(**kwargs):
        captured.update(kwargs)
        return str(src)

    monkeypatch.setattr(hub, "_import_hf_download", lambda: fake_download)
    download_hub_file(HF_FILE, HUGGINGFACE, str(target))

    assert captured["repo_id"] == HF_FILE.repo_id
    assert captured["filename"] == HF_FILE.filename
    assert captured["revision"] == HF_FILE.revision
    assert captured["repo_type"] == "dataset"
    assert captured["cache_dir"] == hub.HUB_CACHE_DIR
    assert target.is_symlink()
    with open(target, "rb") as f:
        assert f.read() == b"hello"


def test_download_hub_file_ms(tmp_path, monkeypatch):
    src = tmp_path / "downloaded.bin"
    src.write_bytes(b"hello")
    target = tmp_path / "placed.bin"
    captured = {}

    def fake_download(**kwargs):
        captured.update(kwargs)
        return str(src)

    monkeypatch.setattr(hub, "_import_ms_download", lambda: fake_download)
    download_hub_file(MS_FILE, MODELSCOPE, str(target))

    assert captured["dataset_id"] == MS_FILE.repo_id
    assert captured["file_path"] == MS_FILE.filename
    assert captured["revision"] == MS_FILE.revision
    assert captured["cache_dir"] == hub.HUB_CACHE_DIR
    with open(target, "rb") as f:
        assert f.read() == b"hello"


def test_download_hub_file_invalid_source(tmp_path):
    with pytest.raises(ValueError, match="Invalid dataset source"):
        download_hub_file(HF_FILE, "oss", str(tmp_path / "x"))


def test_link_into_place_replaces_existing_target(tmp_path):
    src = tmp_path / "src.bin"
    src.write_bytes(b"new")
    target = tmp_path / "target.bin"
    target.write_bytes(b"stale")

    hub.link_into_place(str(src), str(target))

    with open(target, "rb") as f:
        assert f.read() == b"new"


def test_download_hub_file_hf_sdk_missing(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    with pytest.raises(ImportError, match=r"trajdl\[hf\]"):
        download_hub_file(HF_FILE, HUGGINGFACE, str(tmp_path / "x"))


def test_download_hub_file_ms_sdk_missing(monkeypatch, tmp_path):
    # Two failure modes to cover (the modelscope SDK IS installed in dev envs,
    # so a top-level sentinel alone is not enough, nor is a loop alone):
    # 1. Fresh process: no modelscope* key is cached, so a loop over existing
    #    keys neutralises nothing and the real SDK would import fine (a cached
    #    dataset download then succeeds without raising).
    # 2. Primed process: a prior test (e.g. the real-download slow test) already
    #    imported modelscope submodules, caching them in sys.modules. The
    #    `from modelscope.hub... import` then finds the cached submodule key
    #    directly and never consults the blocked parent, bypassing the sentinel.
    # So set the parent sentinel unconditionally AND neutralise every cached
    # modelscope* key, so the import is genuinely blocked in both cases.
    monkeypatch.setitem(sys.modules, "modelscope", None)
    for mod in [
        k for k in sys.modules if k == "modelscope" or k.startswith("modelscope.")
    ]:
        monkeypatch.setitem(sys.modules, mod, None)
    with pytest.raises(ImportError, match=r"trajdl\[ms\]"):
        download_hub_file(MS_FILE, MODELSCOPE, str(tmp_path / "x"))


def test_build_download_error_message_sha_mismatch():
    msg = build_download_error_message(
        "modelscope", MS_FILE, "abc123", actual_sha256="def456"
    )
    assert "Dataset download failed from modelscope." in msg
    assert f"repo: {MS_FILE.repo_id}@{MS_FILE.revision}" in msg
    assert f"file: {MS_FILE.filename}" in msg
    assert "expected sha256: abc123, got: def456" in msg
    assert "TRAJDL_DATASET_SOURCE=modelscope" in msg
    assert "original_dataset_path" in msg


def test_build_download_error_message_sdk_error():
    msg = build_download_error_message(
        "huggingface", HF_FILE, "abc123", error=ConnectionError("boom")
    )
    assert "unavailable (boom)" in msg
    assert "HF_ENDPOINT=https://hf-mirror.com" in msg
    assert "TRAJDL_DATASET_SOURCE=modelscope" in msg


@pytest.mark.slow
def test_modelscope_download_gowalla_real(tmp_path, monkeypatch):
    """Real download from ModelScope-CN (run with `pytest -m slow`).

    Downloads the Gowalla original file through the modelscope SDK, places it
    at a temp target via symlink, and validates size + SHA-256.
    """
    # modelscope ships only through the optional [ms] extra; without it this
    # test must skip (not fail), matching the mamba_ssm guard pattern.
    pytest.importorskip("modelscope")
    monkeypatch.setenv("TRAJDL_DATASET_SOURCE", "modelscope")
    from trajdl.datasets.open_source.conf import GowallaDataset

    ds = GowallaDataset()
    ds._path = str(tmp_path / "gowalla")

    path = ds.download(source="modelscope")

    hasher = Hasher(hasher_type="sha256")
    assert os.path.getsize(path) == ds.size
    assert hasher.digest_file(path) == ds.sha256_original
