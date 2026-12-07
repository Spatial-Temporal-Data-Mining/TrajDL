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

"""JSON persistence for the tokenizers package (pickle-free open format).

Covers the ``trajdl_tokenizer`` JSON roundtrip for every concrete tokenizer
(Simple / LocSeq / T2VEC with and without KD-Tree / TrajCL) and the slot
``Bucketizer``, the legacy-pickle load path (refused by default; behind the
``allow_legacy_pickle`` / ``TRAJDL_ALLOW_LEGACY_TOKENIZER_PICKLE=1`` opt-in it
emits a DeprecationWarning before any payload code runs), and the robustness
face (malformed JSON, foreign format markers, newer schemas, class-refusal,
persisted-state-contract violations, hand-written non-finite / non-integral
payload values, and the documented non-JSON-native value encoding rules).
"""

import json
import pickle
import re
import warnings

import numpy as np
import pytest
from trajdl import (
    Coordinate,
    CoordinateSystem,
    LocSeq,
    RectangleBoundary,
    SimpleGridSystem,
    Trajectory,
)
from trajdl.tokenizers import (
    AbstractTokenizer,
    LocSeqTokenizer,
    SimpleTokenizer,
    T2VECTokenizer,
    TrajCLTokenizer,
)
from trajdl.tokenizers.bucketizers import Bucketizer
from trajdl.tokenizers.serialization import dumps_tokenizer

GPS_BOUNDARY = RectangleBoundary(
    min_point=Coordinate.Wgs84(-8.735152, 40.953673),
    max_point=Coordinate.Wgs84(-8.156309, 41.307945),
)


ENV_FLAG = "TRAJDL_ALLOW_LEGACY_TOKENIZER_PICKLE"


def _web_grid(column_major: bool = False, step_y: float = 500.0) -> SimpleGridSystem:
    # step_y is settable so roundtrip assertions can use a value asymmetric
    # to step_x; a codec that swaps or drops one of the two steps cannot then
    # hide behind equal fixture values.
    return SimpleGridSystem(
        boundary=GPS_BOUNDARY.to_web_mercator(),
        step_x=500.0,
        step_y=step_y,
        column_major=column_major,
    )


def _trajectories() -> list:
    """Deterministic synthetic trajectories around three hot centers."""
    rng = np.random.default_rng(42)
    centers = [(-8.61, 41.14), (-8.65, 41.18), (-8.58, 41.21)]
    trajs = []
    for idx in range(24):
        center = centers[idx % len(centers)]
        pts = center + rng.normal(scale=0.005, size=(50, 2))
        trajs.append(
            Trajectory.from_numpy(
                pts.astype(np.float64), CoordinateSystem.Wgs84, entity_id=str(idx)
            )
        )
    return trajs


def _simple_tokenizer() -> SimpleTokenizer:
    return SimpleTokenizer.from_vocab({"a": 0, "b": 1, "c": 2})


def _locseq_tokenizer() -> LocSeqTokenizer:
    seqs = [
        LocSeq.from_list(seq=["a", "b", "c", "a"], entity_id="t0"),
        LocSeq.from_list(seq=["b", "c", "z"], entity_id="t1"),
    ]
    return LocSeqTokenizer.fit(splits=[seqs], count_start_end_token=True)


def _t2vec_tokenizer(with_kd_tree: bool, step_y: float = 500.0) -> T2VECTokenizer:
    return T2VECTokenizer.fit(
        web_grid=_web_grid(step_y=step_y),
        gps_boundary=GPS_BOUNDARY,
        splits=[_trajectories()],
        max_vocab_size=100,
        min_freq=5,
        with_kd_tree=with_kd_tree,
    )


def _trajcl_tokenizer() -> TrajCLTokenizer:
    return TrajCLTokenizer.fit(web_grid=_web_grid(column_major=True))


def _roundtrip(tokenizer: AbstractTokenizer, path) -> AbstractTokenizer:
    """save_pretrained (JSON) -> read back, with file-shape assertions."""
    tokenizer.save_pretrained(path)
    with open(path, "r", encoding="utf-8") as f:
        doc = json.load(f)
    assert doc["format"] == "trajdl_tokenizer"
    assert doc["schema_version"] == 1
    assert doc["class"] == type(tokenizer).__name__
    loaded = type(tokenizer).load_pretrained(path)
    assert type(loaded) is type(tokenizer)
    assert loaded.vocab == tokenizer.vocab
    assert (loaded.bos, loaded.eos, loaded.unk, loaded.pad, loaded.mask) == (
        tokenizer.bos,
        tokenizer.eos,
        tokenizer.unk,
        tokenizer.pad,
        tokenizer.mask,
    )
    return loaded


def _handwritten_doc(module: str, class_name: str, payload: dict) -> str:
    """A syntactically valid TrajDL tokenizer JSON document, hand-authored."""
    return json.dumps(
        {
            "format": "trajdl_tokenizer",
            "schema_version": 1,
            "module": module,
            "class": class_name,
            "payload": payload,
        }
    )


def _exec_on_load(marker_path: str) -> str:
    """Pickle-payload side effect: create ``marker_path``, return a plain str."""
    with open(marker_path, "w", encoding="utf-8") as f:
        f.write("executed")
    return "executed"


class _ExecOnLoad:
    """Object whose pickle stream calls :func:`_exec_on_load` at load time.

    Classic unpickling-RCE shape: ``pickle.loads`` runs the reduction before
    ``__init__`` (or any type check) gets a chance.  Tests use it to prove the
    legacy-pickle refusal decides BEFORE the payload is executed.
    """

    def __init__(self, marker_path: str):
        self.marker_path = marker_path

    def __reduce__(self):
        return (_exec_on_load, (self.marker_path,))


def test_simple_tokenizer_json_roundtrip(tmp_path):
    tokenizer = _simple_tokenizer()
    loaded = _roundtrip(tokenizer, tmp_path / "toks" / "simple.json")
    loc_seq = ["a", "b", "c", "not-in-vocab"]
    for add in (True, False):
        for return_as in ("py", "np", "pt"):
            got = loaded.encode_locseq(
                loc_seq, add_bos=add, add_eos=add, return_as=return_as
            )
            ref = tokenizer.encode_locseq(
                loc_seq, add_bos=add, add_eos=add, return_as=return_as
            )
            if return_as == "py":
                assert got == ref
            else:
                assert (np.asarray(got) == np.asarray(ref)).all()


def test_locseq_tokenizer_json_roundtrip(tmp_path):
    tokenizer = _locseq_tokenizer()
    loaded = _roundtrip(tokenizer, tmp_path / "locseq.json")
    seqs = [["a", "b"], ["z", "c", "a"], []]
    for seq in seqs:
        assert loaded.encode_locseq(
            seq, add_bos=True, add_eos=True
        ) == tokenizer.encode_locseq(seq, add_bos=True, add_eos=True)
    # id2token is derived state rebuilt on load
    assert loaded.id2token == tokenizer.id2token


def test_none_token_vocab_roundtrip(tmp_path):
    """A ``None`` vocab token survives JSON as ``null`` (pair-list encoding)."""
    tokenizer = LocSeqTokenizer(
        vocab={
            None: 0,
            "[BOS]": 1,
            "[EOS]": 2,
            "[UNK]": 3,
            "[MASK]": 4,
            "[PAD]": 5,
        }
    )
    loaded = _roundtrip(tokenizer, tmp_path / "none_tok.json")
    assert None in loaded.vocab
    assert loaded.id_to_token(0) is None


def test_tuple_vocab_key_rejected(tmp_path):
    """Non-JSON-representable vocab keys raise instead of being coerced."""
    tokenizer = LocSeqTokenizer(
        vocab={
            ("a", "b"): 0,
            "[BOS]": 1,
            "[EOS]": 2,
            "[UNK]": 3,
            "[MASK]": 4,
            "[PAD]": 5,
        }
    )
    with pytest.raises(ValueError, match="not JSON-representable"):
        tokenizer.save_pretrained(tmp_path / "tuple.json")


def test_numpy_int_vocab_ids_roundtrip(tmp_path):
    """numpy integer ids are converted with the documented int() rule."""
    vocab = {
        "a": np.int64(0),
        "[BOS]": np.int64(1),
        "[EOS]": np.int64(2),
        "[UNK]": np.int64(3),
        "[MASK]": np.int64(4),
        "[PAD]": np.int64(5),
    }
    tokenizer = SimpleTokenizer(vocab=vocab)
    loaded = _roundtrip(tokenizer, tmp_path / "np_ids.json")
    assert all(
        isinstance(idx, int) and not isinstance(idx, bool)
        for idx in loaded.vocab.values()
    )


def test_t2vec_json_roundtrip_with_kd_tree(tmp_path):
    tokenizer = _t2vec_tokenizer(with_kd_tree=True, step_y=400.0)
    trajs = _trajectories()[:5]
    expected = [
        tokenizer.encode_traj(traj, add_bos=True, add_eos=True, return_as="py")
        for traj in trajs
    ]
    assert len(tokenizer.nearest_hot_map) != 0  # encoding populated the cache

    loaded = _roundtrip(tokenizer, tmp_path / "t2vec.json")
    # transient cache is rebuilt empty, derived KD-Tree is rebuilt
    assert loaded.nearest_hot_map == {}
    assert loaded.with_kd_tree is True
    assert loaded.hot_locations == tokenizer.hot_locations
    assert loaded.unknown_loc_tag == tokenizer.unknown_loc_tag
    assert loaded.boundary == tokenizer.boundary
    assert loaded.web_grid.boundary == tokenizer.web_grid.boundary
    # step_x and step_y are separate persisted fields: the fixture grid uses
    # asymmetric steps so a dropped or swapped step fails here.
    assert loaded.web_grid.step_x == tokenizer.web_grid.step_x == 500.0
    assert loaded.web_grid.step_y == tokenizer.web_grid.step_y == 400.0
    assert loaded.web_grid.column_major == tokenizer.web_grid.column_major

    got = [
        loaded.encode_traj(traj, add_bos=True, add_eos=True, return_as="py")
        for traj in trajs
    ]
    assert got == expected
    assert len(loaded.nearest_hot_map) != 0

    # nearest-neighbor queries agree on the rebuilt tree
    dists, neighbors = loaded.k_nearest_hot_loc(tokenizer.hot_locations[:8], 3)
    ref_dists, ref_neighbors = tokenizer.k_nearest_hot_loc(
        tokenizer.hot_locations[:8], 3
    )
    np.testing.assert_allclose(dists, ref_dists)
    assert neighbors == ref_neighbors


def test_t2vec_json_roundtrip_without_kd_tree(tmp_path):
    tokenizer = _t2vec_tokenizer(with_kd_tree=False)
    trajs = _trajectories()[:5]
    loaded = _roundtrip(tokenizer, tmp_path / "t2vec_nokd.json")
    assert loaded.with_kd_tree is False
    assert loaded.kdtree is None
    for traj in trajs:
        assert (
            loaded.encode_traj(traj, return_as="np").tolist()
            == tokenizer.encode_traj(traj, return_as="np").tolist()
        )


def test_trajcl_json_roundtrip(tmp_path):
    tokenizer = _trajcl_tokenizer()
    trajs = _trajectories()[:5]
    loaded = _roundtrip(tokenizer, tmp_path / "trajcl.json")
    assert loaded.web_grid.boundary == tokenizer.web_grid.boundary
    assert loaded.web_grid.column_major is True
    for traj in trajs:
        ref = tokenizer.encode_traj(traj, add_start_end_token=True, return_coords=True)
        got = loaded.encode_traj(traj, add_start_end_token=True, return_coords=True)
        assert got.token_ids == ref.token_ids
        np.testing.assert_array_equal(
            got.coords.to_numpy()[0], ref.coords.to_numpy()[0]
        )


def test_t2vec_custom_unknown_loc_tag_preserved(tmp_path):
    """A customized out-of-boundary tag survives the roundtrip (the legacy
    pickle preserved it verbatim, so the JSON path must too).
    """
    tokenizer = _t2vec_tokenizer(with_kd_tree=False)
    tokenizer.unknown_loc_tag = "[CUSTOM_OOV]"
    loaded = _roundtrip(tokenizer, tmp_path / "t2vec_tag.json")
    assert loaded.unknown_loc_tag == "[CUSTOM_OOV]"


def test_t2vec_tampered_hot_coordinates_rejected(tmp_path):
    tokenizer = _t2vec_tokenizer(with_kd_tree=True)
    path = tmp_path / "t2vec.json"
    tokenizer.save_pretrained(path)
    with open(path, "r", encoding="utf-8") as f:
        doc = json.load(f)
    doc["payload"]["hot_coordinates"][0] = [1.0]  # malformed coordinate row
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="hot coordinate must be an"):
        T2VECTokenizer.load_pretrained(path)


def test_bucketizer_json_roundtrip(tmp_path):
    bucketizer = Bucketizer(lower_bound=10.0, upper_bound=50.0, num_buckets=10)
    bucketizer.save(tmp_path / "slot" / "bucketizer.json")
    with open(tmp_path / "slot" / "bucketizer.json", "r", encoding="utf-8") as f:
        doc = json.load(f)
    assert doc["format"] == "trajdl_tokenizer"
    assert doc["class"] == "Bucketizer"
    loaded = Bucketizer.load(tmp_path / "slot" / "bucketizer.json")
    # bucket_size is derived state recomputed on load
    assert loaded.bucket_size == bucketizer.bucket_size
    assert loaded.lower_bound == 10.0 and loaded.upper_bound == 50.0
    for value in [-1, 10, 20, 49, 50, 51]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            assert loaded.get_bucket_index(value) == bucketizer.get_bucket_index(value)


def test_bucketizer_int_bounds_type_fidelity(tmp_path):
    """Integer bounds stay integers across the JSON roundtrip (repr fidelity:
    the out-of-bounds RuntimeWarning message embeds their repr).
    """
    bucketizer = Bucketizer(lower_bound=10, upper_bound=50, num_buckets=10)
    path = tmp_path / "bucketizer.json"
    bucketizer.save(path)
    loaded = Bucketizer.load(path)
    assert type(loaded.lower_bound) is type(bucketizer.lower_bound)
    assert type(loaded.upper_bound) is type(bucketizer.upper_bound)
    for value in [-1, 51]:
        with pytest.warns(
            RuntimeWarning,
            match=re.escape(
                f"Value {value} is out of bounds ({bucketizer.lower_bound}, {bucketizer.upper_bound})"
            ),
        ):
            loaded.get_bucket_index(value)


def test_legacy_pickle_load_behind_opt_in(tmp_path):
    tokenizer = _locseq_tokenizer()
    path = tmp_path / "legacy.pkl"
    with open(path, "wb") as f:
        pickle.dump(tokenizer, f)

    with pytest.warns(DeprecationWarning, match=re.escape("legacy pickle")):
        loaded = AbstractTokenizer.load_pretrained(path, allow_legacy_pickle=True)

    assert isinstance(loaded, LocSeqTokenizer)
    assert loaded.vocab == tokenizer.vocab
    assert loaded.encode_locseq(["a", "z"]) == tokenizer.encode_locseq(["a", "z"])


def test_legacy_pickle_bucketizer_behind_opt_in(tmp_path):
    bucketizer = Bucketizer(lower_bound=0.0, upper_bound=9.0, num_buckets=3)
    path = tmp_path / "legacy_bucket.pkl"
    with open(path, "wb") as f:
        pickle.dump(bucketizer, f)

    with pytest.warns(DeprecationWarning, match=re.escape("legacy pickle")):
        loaded = Bucketizer.load(path, allow_legacy_pickle=True)
    assert loaded.bucket_size == bucketizer.bucket_size


def test_legacy_pickle_non_tokenizer_rejected(tmp_path):
    path = tmp_path / "evil.pkl"
    with open(path, "wb") as f:
        pickle.dump({"not": "a tokenizer"}, f)
    with pytest.warns(DeprecationWarning):
        with pytest.raises(ValueError, match="does not hold an AbstractTokenizer"):
            AbstractTokenizer.load_pretrained(path, allow_legacy_pickle=True)


def test_legacy_pickle_refused_by_default(tmp_path):
    """Default face refuses the legacy pickle and names the risk and the flag."""
    tokenizer = _locseq_tokenizer()
    path = tmp_path / "legacy.pkl"
    with open(path, "wb") as f:
        pickle.dump(tokenizer, f)

    with pytest.raises(ValueError, match="refused by default") as excinfo:
        AbstractTokenizer.load_pretrained(path)
    message = str(excinfo.value)
    assert "unpickling executes arbitrary code" in message
    assert "allow_legacy_pickle" in message
    assert ENV_FLAG in message

    # The refusal is format-level, not class-level: a concrete class entry
    # point refuses the same file too.
    with pytest.raises(ValueError, match="refused by default"):
        SimpleTokenizer.load_pretrained(path)


def test_legacy_pickle_bucketizer_refused_by_default(tmp_path):
    bucketizer = Bucketizer(lower_bound=0.0, upper_bound=9.0, num_buckets=3)
    path = tmp_path / "legacy_bucket.pkl"
    with open(path, "wb") as f:
        pickle.dump(bucketizer, f)
    with pytest.raises(ValueError, match="refused by default"):
        Bucketizer.load(path)


def test_legacy_pickle_refusal_never_executes_payload(tmp_path):
    """The refusal decides before ``pickle.loads``: a payload with a load-time
    side effect is refused without the side effect ever running.
    """
    marker = tmp_path / "executed.marker"
    path = tmp_path / "evil.pkl"
    path.write_bytes(pickle.dumps(_ExecOnLoad(str(marker))))

    with pytest.raises(ValueError, match="refused by default"):
        AbstractTokenizer.load_pretrained(path)
    assert not marker.exists()


def test_legacy_pickle_granted_warns_before_payload_executes(tmp_path):
    """Granted face ordering: DeprecationWarning first, then (and only then)
    the payload executes, then the post-loads type gate rejects it.

    The ordering is proven with warn-as-error: escalating DeprecationWarning
    to an exception aborts the load inside ``warnings.warn`` — if the marker
    is still absent afterwards, the warning (and therefore the decision to
    execute) strictly preceded ``pickle.loads``.
    """
    marker = tmp_path / "executed.marker"
    path = tmp_path / "evil.pkl"
    path.write_bytes(pickle.dumps(_ExecOnLoad(str(marker))))

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        with pytest.raises(DeprecationWarning, match="legacy pickle"):
            AbstractTokenizer.load_pretrained(path, allow_legacy_pickle=True)
    assert not marker.exists()  # the warn call happened before any unpickling

    with pytest.warns(DeprecationWarning, match=re.escape("legacy pickle")):
        with pytest.raises(ValueError, match="does not hold an AbstractTokenizer"):
            AbstractTokenizer.load_pretrained(path, allow_legacy_pickle=True)
    assert marker.exists()  # warned face: payload ran, then the type gate fired


def test_legacy_pickle_env_var_opt_in(tmp_path, monkeypatch):
    """TRAJDL_ALLOW_LEGACY_TOKENIZER_PICKLE=1 is the config-boundary opt-in;
    any other value keeps the refusal.
    """
    bucketizer = Bucketizer(lower_bound=0.0, upper_bound=9.0, num_buckets=3)
    path = tmp_path / "legacy_bucket.pkl"
    with open(path, "wb") as f:
        pickle.dump(bucketizer, f)

    monkeypatch.setenv(ENV_FLAG, "1")
    with pytest.warns(DeprecationWarning, match=re.escape("legacy pickle")):
        loaded = Bucketizer.load(path)
    assert loaded.bucket_size == bucketizer.bucket_size

    monkeypatch.setenv(ENV_FLAG, "0")
    with pytest.raises(ValueError, match="refused by default"):
        Bucketizer.load(path)
    monkeypatch.setenv(ENV_FLAG, "true")
    with pytest.raises(ValueError, match="refused by default"):
        Bucketizer.load(path)


def test_env_var_opt_in_makes_no_difference_to_json(tmp_path, monkeypatch):
    """A JSON document loads identically with the env opt-in set (the flag
    only gates the pickle branch).
    """
    tokenizer = _simple_tokenizer()
    path = tmp_path / "simple.json"
    tokenizer.save_pretrained(path)
    monkeypatch.setenv(ENV_FLAG, "1")
    loaded = SimpleTokenizer.load_pretrained(path)
    assert loaded.vocab == tokenizer.vocab


def test_utils_loaders_refuse_and_thread_opt_in(tmp_path):
    """trajdl.utils.load_tokenizer / load_bucketizer route through the flag."""
    from trajdl.utils import load_bucketizer, load_tokenizer

    tokenizer = _simple_tokenizer()
    tokenizer_path = tmp_path / "tok.pkl"
    with open(tokenizer_path, "wb") as f:
        pickle.dump(tokenizer, f)
    bucketizer = Bucketizer(lower_bound=0.0, upper_bound=9.0, num_buckets=3)
    bucketizer_path = tmp_path / "bucket.pkl"
    with open(bucketizer_path, "wb") as f:
        pickle.dump(bucketizer, f)

    with pytest.raises(ValueError, match="refused by default"):
        load_tokenizer(str(tokenizer_path))
    with pytest.raises(ValueError, match="refused by default"):
        load_bucketizer(str(bucketizer_path))

    with pytest.warns(DeprecationWarning, match=re.escape("legacy pickle")):
        loaded = load_tokenizer(str(tokenizer_path), allow_legacy_pickle=True)
    assert loaded.vocab == tokenizer.vocab
    with pytest.warns(DeprecationWarning, match=re.escape("legacy pickle")):
        loaded_bucketizer = load_bucketizer(
            str(bucketizer_path), allow_legacy_pickle=True
        )
    assert loaded_bucketizer.num_buckets == 3

    # live instances still pass through untouched, flag or no flag
    assert load_tokenizer(tokenizer) is tokenizer
    assert load_bucketizer(bucketizer) is bucketizer


def test_malformed_json_raises_clear_error(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text('{"format": "trajdl_tokenizer", ', encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        AbstractTokenizer.load_pretrained(path)


def test_foreign_format_marker_rejected(tmp_path):
    path = tmp_path / "other.json"
    path.write_text(json.dumps({"format": "something_else"}), encoding="utf-8")
    with pytest.raises(ValueError, match="not a TrajDL tokenizer file"):
        AbstractTokenizer.load_pretrained(path)


def test_newer_schema_version_rejected(tmp_path):
    path = tmp_path / "future.json"
    path.write_text(
        json.dumps(
            {
                "format": "trajdl_tokenizer",
                "schema_version": 99,
                "module": "trajdl.tokenizers.simple",
                "class": "SimpleTokenizer",
                "payload": {"vocab": []},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="newer than this TrajDL version"):
        AbstractTokenizer.load_pretrained(path)


def test_class_outside_trajdl_rejected(tmp_path):
    path = tmp_path / "evil.json"
    path.write_text(
        json.dumps(
            {
                "format": "trajdl_tokenizer",
                "schema_version": 1,
                "module": "os",
                "class": "system",
                "payload": {},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="refusing to import arbitrary classes"):
        AbstractTokenizer.load_pretrained(path)


def test_unregistered_trajdl_class_rejected(tmp_path):
    path = tmp_path / "unregistered.json"
    path.write_text(
        json.dumps(
            {
                "format": "trajdl_tokenizer",
                "schema_version": 1,
                "module": "trajdl.tokenizers.abstract",
                "class": "AbstractTokenizer",
                "payload": {"vocab": []},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="no JSON codec"):
        AbstractTokenizer.load_pretrained(path)


def test_state_contract_violation_rejected(tmp_path):
    tokenizer = _locseq_tokenizer()
    tokenizer.surprise = "new state without a contract entry"
    with pytest.raises(ValueError, match="persisted-state contract"):
        tokenizer.save_pretrained(tmp_path / "extra.json")


def test_save_creates_missing_folders(tmp_path):
    tokenizer = _simple_tokenizer()
    path = tmp_path / "a" / "b" / "c" / "simple.json"
    tokenizer.save_pretrained(path)
    assert path.exists()
    assert isinstance(SimpleTokenizer.load_pretrained(path), SimpleTokenizer)


# --- t2vec holes (audit P3-B) -------------------------------------------


def test_t2vec_hot_locations_without_kd_tree_roundtrip(tmp_path):
    """hot_locations is persisted contract state, not tree-internal state.

    A hand-built tokenizer with with_kd_tree=False but hot_locations populated
    (kdtree=None) must round-trip its hot_locations faithfully; silently
    returning hot_locations=None loses data the library itself was holding.
    """
    vocab = {"G_1_1": 0, "[BOS]": 1, "[EOS]": 2, "[UNK]": 3, "[MASK]": 4, "[PAD]": 5}
    tokenizer = T2VECTokenizer(
        web_grid=_web_grid(),
        gps_boundary=GPS_BOUNDARY,
        vocab=vocab,
        with_kd_tree=False,
        hot_locations=["G_1_1"],
        kdtree=None,
    )
    loaded = _roundtrip(tokenizer, tmp_path / "t2vec_hotlocs.json")
    assert loaded.with_kd_tree is False
    assert loaded.kdtree is None
    assert loaded.hot_locations == ["G_1_1"]


def test_t2vec_hot_locations_non_str_rejected(tmp_path):
    """Faithful persistence still type-gates entries (no smuggled objects)."""
    vocab = {"G_1_1": 0, "[BOS]": 1, "[EOS]": 2, "[UNK]": 3, "[MASK]": 4, "[PAD]": 5}
    tokenizer = T2VECTokenizer(
        web_grid=_web_grid(),
        gps_boundary=GPS_BOUNDARY,
        vocab=vocab,
        with_kd_tree=False,
        hot_locations=[("G", "1")],  # tuple, not str
        kdtree=None,
    )
    with pytest.raises(ValueError, match="hot location must be a str"):
        tokenizer.save_pretrained(tmp_path / "bad_hotlocs.json")


def test_t2vec_coordinates_without_tree_rejected(tmp_path):
    """Hand-written doc pairing hot_coordinates with with_kd_tree=False is
    inconsistent state (the encoder never writes it): refused, not dropped.
    """
    tokenizer = _t2vec_tokenizer(with_kd_tree=True)
    path = tmp_path / "t2vec.json"
    tokenizer.save_pretrained(path)
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["payload"]["with_kd_tree"] = False
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(
        ValueError, match="hot_coordinates are present while with_kd_tree is False"
    ):
        T2VECTokenizer.load_pretrained(path)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_t2vec_handwritten_non_finite_coordinate_rejected(tmp_path, bad):
    """json.loads accepts NaN/Infinity literals; the decode face must still
    refuse non-finite coordinates before feeding the KD-Tree.
    """
    tokenizer = _t2vec_tokenizer(with_kd_tree=True)
    path = tmp_path / "t2vec.json"
    tokenizer.save_pretrained(path)
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["payload"]["hot_coordinates"][0][0] = bad
    # json.dumps (allow_nan=True default) writes the bare NaN/Infinity
    # literals a hand-written file would carry.
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="hot coordinate must be finite"):
        T2VECTokenizer.load_pretrained(path)


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_handwritten_non_finite_grid_step_rejected(tmp_path, bad):
    payload = json.loads(dumps_tokenizer(_t2vec_tokenizer(with_kd_tree=False)))[
        "payload"
    ]
    payload["web_grid"]["step_y"] = bad
    path = tmp_path / "hand_t2vec.json"
    path.write_text(
        _handwritten_doc("trajdl.tokenizers.t2vec", "T2VECTokenizer", payload),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="grid step_y must be finite"):
        T2VECTokenizer.load_pretrained(path)


# --- hand-written payload validation (audit P3-D) ------------------------


@pytest.mark.parametrize("bad_id", [float("nan"), float("inf"), 1.5, "1", True])
def test_handwritten_vocab_id_must_be_integral(tmp_path, bad_id):
    """A hand-written vocab entry with a NaN / float / string / bool id is
    refused by the integer rule, not coerced.
    """
    payload = {"vocab": [["G_1_1", bad_id]]}
    path = tmp_path / "hand_vocab.json"
    path.write_text(
        _handwritten_doc("trajdl.tokenizers.locseq", "LocSeqTokenizer", payload),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="must be an integer"):
        LocSeqTokenizer.load_pretrained(path)


def test_bucketizer_numpy_float32_bounds_widen_to_float64(tmp_path):
    """Pinned widening rule (see serialization._as_number): numpy
    floating-point scalars are converted with float(), so an np.float32 bound
    widens to the exact float64 representation of that float32 value, and the
    derived bucket_size is recomputed at float64 precision on load.
    """
    exact = Bucketizer(
        lower_bound=np.float32(0.5), upper_bound=np.float32(50.0), num_buckets=10
    )
    exact_path = tmp_path / "bucket_exact.json"
    exact.save(exact_path)
    loaded = Bucketizer.load(exact_path)
    assert type(loaded.lower_bound) is float
    assert loaded.lower_bound == float(np.float32(0.5)) == 0.5
    assert loaded.bucket_size == (50.0 - 0.5) / 10

    lossy = Bucketizer(
        lower_bound=np.float32(0.1), upper_bound=np.float32(50.0), num_buckets=10
    )
    lossy_path = tmp_path / "bucket_lossy.json"
    lossy.save(lossy_path)
    loaded_lossy = Bucketizer.load(lossy_path)
    # widening is pinned: the stored value is float(np.float32(0.1)) (the
    # float32 digit noise), NOT the decimal 0.1 the caller wrote.
    assert loaded_lossy.lower_bound == float(np.float32(0.1))
    assert loaded_lossy.lower_bound != 0.1


@pytest.mark.parametrize(
    "override, match",
    [
        ({"num_buckets": 0}, "num_buckets must be an integer >= 1"),
        ({"num_buckets": -3}, "num_buckets must be an integer >= 1"),
        ({"num_buckets": 1.5}, "num_buckets must be an integer"),
        ({"lower_bound": 50.0, "upper_bound": 10.0}, "lower_bound < upper_bound"),
        ({"lower_bound": 10.0, "upper_bound": 10.0}, "lower_bound < upper_bound"),
    ],
)
def test_bucketizer_decode_rejects_invalid_state(tmp_path, override, match):
    """Decode-side validation: num_buckets=0 would ZeroDivisionError inside
    the constructor and inverted/degenerate bounds would build a silently
    broken bucketizer; both get a clear ValueError instead.
    """
    payload = {"lower_bound": 10.0, "upper_bound": 50.0, "num_buckets": 10}
    payload.update(override)
    path = tmp_path / "hand_bucketizer.json"
    path.write_text(
        _handwritten_doc("trajdl.tokenizers.slot", "Bucketizer", payload),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=match):
        Bucketizer.load(path)
