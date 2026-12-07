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

"""Open-format persistence for the tokenizers package (JSON, not pickle).

Pickle loading executes arbitrary code from the file it reads and pins the
pickled class paths across library versions, so tokenizer files shipped with
open-source models must not be pickles.  This module defines the replacement:
a plain JSON document

.. code-block:: json

    {
      "format": "trajdl_tokenizer",
      "schema_version": 1,
      "module": "trajdl.tokenizers.t2vec",
      "class": "T2VECTokenizer",
      "payload": { ... per-class persisted state ... }
    }

Persisted-state contract
------------------------
Each persisted class declares an explicit **contract** (see ``CODECS`` below)
listing the attribute names the codec reads (``persisted``), the caches that
are deliberately *not* written and rebuilt empty on load (``transient``), and
the attributes recomputed by the constructor from the persisted state
(``derived``).  ``dumps_tokenizer`` refuses (``ValueError``) to serialize an
instance whose ``__dict__`` deviates from its contract, so a future attribute
can never be silently dropped from or smuggled into the file -- adding state
means registering it in the contract first.  Persisted fields are also
validated on the decode side (finite floats, integral ids, self-consistent
combinations such as ``hot_coordinates`` only alongside ``with_kd_tree``), so
a hand-edited document cannot smuggle broken state into a live object.

Derived state is never serialized; it is rebuilt on load.  Concretely:

* ``id2token`` and the special-token ids are rebuilt by
  ``AbstractTokenizer.__init__`` from ``vocab``;
* the T2Vec KD-Tree is rebuilt from the persisted hot-location coordinate
  arrays (``sklearn`` is re-imported lazily, only for this class); the
  ``nearest_hot_map`` cache starts empty;
* the ``Bucketizer`` bucket size is recomputed by its constructor;
* the TrajCL one-shot OOV warning latch starts unset.

Module relocations
------------------
The document pins the class's module path verbatim (the ``module`` key), so a
module move would otherwise orphan every artifact saved before it.  Loads
remap old module paths through ``RELOCATED_MODULES`` below before resolving
the class, so documents written against a pre-relocation layout keep loading
with no file migration.

Encoding rules for non-JSON-native values (no silent lossy conversion):

* vocabularies are stored as **lists of ``[token, id]`` pairs**, not JSON
  objects: ``LocSeqTokenizer._build_vocab`` may carry a ``None`` token, and
  JSON object keys would coerce ``None`` to the string ``"null"`` and lose
  that distinction.  Keys must be ``str`` or ``None``; anything else raises.
* ``numpy.integer`` / ``numpy.floating`` scalars are converted with an
  explicit ``int()`` / ``float()`` rule (recognized through the stdlib
  ``numbers`` ABCs, so this module never imports numpy itself); ``bool`` is
  rejected where an int is expected and non-``bool`` values are rejected
  where a flag is expected.
  Plain integers and floats keep their JSON integer/float type on the
  roundtrip (the ``Bucketizer`` bounds rely on this: their reprs appear
  verbatim in its out-of-bounds warning message).
* Non-finite floats are rejected (``json.dumps`` runs with
  ``allow_nan=False``; boundary checks reject NaN explicitly).
* ``RectangleBoundary`` carries a coordinate system that ``to_list()`` drops,
  and ``RectangleBoundary.from_list`` silently reinterprets values as WGS84,
  so the boundary is stored as ``{"cs": "wgs84" | "web_mercator", "values":
  [min_x, min_y, max_x, max_y]}``.  The coordinate system is identified by
  the exact identity of the projections (``to_web_mercator`` / ``to_wgs84``
  return the value unchanged when already in that system, so the conversion
  is a no-op exactly for the matching system).
* The KD-Tree hot coordinates are stored as JSON lists of ``[x, y]`` pairs
  rather than a sibling ``.npy`` sidecar: the tree data is vocabulary-sized
  (one point per hot location, not per trajectory point), and a single
  self-contained file keeps ``save_pretrained(path)`` path semantics
  unchanged (one file in, one file out).
* ``numpy.floating`` bounds widen through ``float()``: an ``np.float32``
  bound is stored as the exact float64 representation of that float32 value
  (so the float32 digit noise, e.g. ``0.1`` -> ``0.10000000149011612``) and
  the derived ``bucket_size`` is recomputed at float64 precision on load.

Legacy pickle loading (explicit opt-in)
---------------------------------------
Any file whose first non-space byte is not ``{`` is a legacy pickle and is
**refused by default**: unpickling executes arbitrary code embedded in the
file, and the AbstractTokenizer / Bucketizer type gate can only run *after*
that code has already executed, so the gate never protects a refused load.
A file is only unpickled after an explicit opt-in -- the
``allow_legacy_pickle=True`` kwarg on the public loaders, or the environment
variable ``TRAJDL_ALLOW_LEGACY_TOKENIZER_PICKLE=1`` (exact value ``"1"``) at
the config boundary.  On the granted path a :class:`DeprecationWarning` is
emitted *before* :func:`pickle.loads` runs (the payload executes only after
the caller has been warned) and the loaded object still has to pass the type
gate; support for the pickle face will be removed in a future version.
"""

import importlib
import json
import math
import numbers
import os
import pickle
import warnings
from typing import Any, Dict, List, Tuple, Union

#: Key of the format marker inside the JSON document.
FORMAT_KEY = "format"
#: Value of the format marker identifying a TrajDL tokenizers document.
FORMAT_NAME = "trajdl_tokenizer"
#: Current document schema version (``schema_version`` key).
SCHEMA_VERSION = 1
#: Environment variable accepted at the config boundary as the package-wide
#: opt-in for legacy-pickle tokenizer loads (the kwarg form is
#: ``allow_legacy_pickle=True`` on the public loaders); only the exact value
#: ``"1"`` grants it.
LEGACY_PICKLE_ENV_VAR = "TRAJDL_ALLOW_LEGACY_TOKENIZER_PICKLE"


def _legacy_pickle_granted(allow_legacy_pickle: bool) -> bool:
    """Whether the caller opted in to legacy-pickle loads (kwarg or env var)."""
    if allow_legacy_pickle:
        return True
    return os.environ.get(LEGACY_PICKLE_ENV_VAR, "") == "1"


def _as_int(value: Any, what: str) -> int:
    """Return ``value`` as a plain ``int`` or raise a descriptive error.

    Explicit rule: integers and integer scalars (``numbers.Integral`` —
    Python ``int`` and ``numpy.integer`` both register there) are converted
    with ``int()``; booleans and all other types raise, so a lossy coercion
    can never happen silently.  The format machinery deliberately checks
    scalar types through the stdlib ``numbers`` ABCs instead of importing
    numpy, keeping this module's import surface stdlib-only.
    """
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(
            f"{what} must be an integer (numpy integer scalars are "
            f"converted), got {value!r} of type {type(value).__name__}"
        )
    return int(value)


def _as_float(value: Any, what: str) -> float:
    """Return finite ``value`` as a plain ``float`` or raise descriptively.

    Explicit rule: real numbers (``numbers.Real`` — covers Python int/float
    and numpy integer/floating scalars) are converted with ``float()``;
    booleans, non-finite values, and other types raise.
    """
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(
            f"{what} must be a real number (numpy floating-point scalars "
            f"are converted), got {value!r} of type {type(value).__name__}"
        )
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{what} must be finite, got {value!r}")
    return result


def _as_number(value: Any, what: str) -> Union[int, float]:
    """Return finite ``value`` preserving its integer/float JSON type.

    Like :func:`_as_float` but type-faithful: a Python/numpy ``int`` stays a
    JSON integer and decodes back to ``int``, a float round-trips as
    ``float``.  The ``Bucketizer`` bounds use this so user-visible
    reprs built from them (e.g. the out-of-bounds warning message) survive
    the roundtrip unchanged.
    """
    if isinstance(value, bool):
        raise ValueError(f"{what} must be a number, got {value!r} of type bool")
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        result = float(value)
        if not math.isfinite(result):
            raise ValueError(f"{what} must be finite, got {value!r}")
        return result
    raise ValueError(
        f"{what} must be a real number (numpy scalar types are converted), "
        f"got {value!r} of type {type(value).__name__}"
    )


def _as_bool(value: Any, what: str) -> bool:
    """Return ``value`` as a ``bool`` or raise a descriptive error."""
    if not isinstance(value, bool):
        raise ValueError(
            f"{what} must be a bool, got {value!r} of type {type(value).__name__}"
        )
    return value


class _Codec:
    """Persisted-state contract and payload codecs for one class.

    Parameters
    ----------
    persisted : Tuple[str, ...]
        Attribute names read by ``encode`` and written into the payload.
    transient : Tuple[str, ...]
        Instance attributes that exist at runtime but are deliberately not
        persisted and rebuilt (typically empty) by ``decode``.
    derived : Tuple[str, ...]
        Attributes recomputed by the constructor from the persisted state.
    encode : Callable[[object], dict]
        Builds the JSON-ready payload from a live instance.
    decode : Callable[[dict, type], object]
        Rebuilds the instance from the validated payload and class.
    """

    def __init__(self, persisted, transient, derived, encode, decode):
        self.persisted = tuple(persisted)
        self.transient = tuple(transient)
        self.derived = tuple(derived)
        self.encode = encode
        self.decode = decode

    def check(self, obj: object) -> None:
        """Assert ``vars(obj)`` matches the contract exactly (raise otherwise)."""
        state = set(vars(obj))
        allowed = set(self.persisted) | set(self.transient) | set(self.derived)
        undeclared = state - allowed
        missing = (set(self.persisted) | set(self.derived)) - state
        if undeclared or missing:
            raise ValueError(
                f"{type(obj).__name__} state does not match its persisted-state "
                f"contract: undeclared attributes {sorted(undeclared)}, missing "
                f"{sorted(missing)}. Register the new state in "
                f"trajdl.tokenizers.serialization.CODECS instead of serializing "
                "it implicitly."
            )


def _encode_vocab(vocab: Dict[Any, int]) -> List[list]:
    """Encode a vocabulary as a list of ``[token, id]`` pairs (see module docstring)."""
    pairs = []
    for token, idx in vocab.items():
        if token is not None and not isinstance(token, str):
            raise ValueError(
                f"vocab token {token!r} of type {type(token).__name__} is not "
                "JSON-representable (expected str or None); refusing to coerce "
                "it to a JSON object key"
            )
        pairs.append([token, _as_int(idx, f"vocab id of {token!r}")])
    return pairs


def _decode_vocab(pairs: Any) -> Dict[Any, int]:
    """Inverse of :func:`_encode_vocab`."""
    if not isinstance(pairs, list):
        raise ValueError(
            f"vocab payload must be a list of [token, id] pairs, got {pairs!r}"
        )
    vocab = {}
    for pair in pairs:
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError(f"vocab entry must be a [token, id] pair, got {pair!r}")
        token, idx = pair
        if token is not None and not isinstance(token, str):
            raise ValueError(f"vocab token must be str or null, got {token!r}")
        vocab[token] = _as_int(idx, f"vocab id of {token!r}")
    return vocab


def _encode_boundary(boundary: Any) -> Dict[str, Any]:
    """Encode a ``RectangleBoundary`` with its coordinate system (see module docstring)."""
    to_web = boundary.to_web_mercator()
    to_wgs = boundary.to_wgs84()
    if boundary == to_web and boundary != to_wgs:
        cs = "web_mercator"
    elif boundary == to_wgs and boundary != to_web:
        cs = "wgs84"
    else:
        raise ValueError(
            f"cannot identify the coordinate system of boundary {boundary!r}: "
            "both projections are identities (only possible for a degenerate "
            "all-zero boundary) or neither is"
        )
    return {
        "cs": cs,
        "values": [_as_float(v, "boundary value") for v in boundary.to_list()],
    }


def _decode_boundary(data: Any) -> Any:
    """Inverse of :func:`_encode_boundary`."""
    from .. import Coordinate, RectangleBoundary

    if not isinstance(data, dict) or set(data) != {"cs", "values"}:
        raise ValueError(
            f"boundary payload must have exactly the keys 'cs' and 'values', got {data!r}"
        )
    cs = data["cs"]
    values = data["values"]
    if cs not in ("wgs84", "web_mercator"):
        raise ValueError(f"boundary cs must be 'wgs84' or 'web_mercator', got {cs!r}")
    if not isinstance(values, list) or len(values) != 4:
        raise ValueError(
            f"boundary values must be a list [min_x, min_y, max_x, max_y], got {values!r}"
        )
    min_x, min_y, max_x, max_y = (_as_float(v, "boundary value") for v in values)
    if cs == "wgs84":
        min_point = Coordinate.from_wgs84(min_x, min_y)
        max_point = Coordinate.from_wgs84(max_x, max_y)
    else:
        min_point = Coordinate.from_web_mercator(min_x, min_y)
        max_point = Coordinate.from_web_mercator(max_x, max_y)
    return RectangleBoundary(min_point=min_point, max_point=max_point)


def _encode_grid(grid: Any) -> Dict[str, Any]:
    """Encode a ``SimpleGridSystem`` (fully rebuildable from its constructor inputs)."""
    return {
        "boundary": _encode_boundary(grid.boundary),
        "step_x": _as_float(grid.step_x, "grid step_x"),
        "step_y": _as_float(grid.step_y, "grid step_y"),
        "column_major": _as_bool(grid.column_major, "grid column_major"),
    }


def _decode_grid(data: Any) -> Any:
    """Inverse of :func:`_encode_grid`."""
    from .. import SimpleGridSystem

    expected = {"boundary", "step_x", "step_y", "column_major"}
    if not isinstance(data, dict) or set(data) != expected:
        raise ValueError(
            f"grid payload must have exactly the keys {sorted(expected)}, got {data!r}"
        )
    return SimpleGridSystem(
        boundary=_decode_boundary(data["boundary"]),
        step_x=_as_float(data["step_x"], "grid step_x"),
        step_y=_as_float(data["step_y"], "grid step_y"),
        column_major=_as_bool(data["column_major"], "grid column_major"),
    )


def _encode_vocab_only(tokenizer: Any) -> Dict[str, Any]:
    return {"vocab": _encode_vocab(tokenizer.vocab)}


def _decode_vocab_only(payload: Any, cls: type) -> Any:
    _check_payload_keys(payload, {"vocab"})
    return cls(vocab=_decode_vocab(payload["vocab"]))


def _encode_t2vec(tokenizer: Any) -> Dict[str, Any]:
    if tokenizer.with_kd_tree:
        if tokenizer.kdtree is None or tokenizer.hot_locations is None:
            raise ValueError(
                "T2VECTokenizer.with_kd_tree is True but the tokenizer carries "
                "no KD-Tree / hot locations to persist"
            )
        # ``get_arrays()[0]`` is the (n_points, 2) data array the tree was
        # built from (positional in the builder's input order); the tuple has
        # 2 entries on older sklearn and 4 on newer, so index instead of
        # unpacking.
        data = tokenizer.kdtree.get_arrays()[0]
        if data.ndim != 2 or data.shape[1] != 2:
            raise ValueError(
                f"KD-Tree data must be a (n_points, 2) array, got shape {data.shape}"
            )
        if data.shape[0] != len(tokenizer.hot_locations):
            raise ValueError(
                f"KD-Tree holds {data.shape[0]} points but hot_locations has "
                f"{len(tokenizer.hot_locations)} entries; the tree must index "
                "hot_locations positionally"
            )
        # Row-wise float() conversion instead of a whole-array .tolist()
        # materialization (C12 discipline; save-time, vocabulary-sized).
        hot_coordinates = [
            [_as_float(row[0], "hot coordinate"), _as_float(row[1], "hot coordinate")]
            for row in data
        ]
        hot_locations = [
            _require_str(loc, "hot location") for loc in tokenizer.hot_locations
        ]
    else:
        if tokenizer.kdtree is not None:
            raise ValueError(
                "T2VECTokenizer carries a KD-Tree while with_kd_tree is False; "
                "refusing to drop it silently (the JSON format only persists "
                "the tree when it is actually used)"
            )
        # hot_locations is independent persisted contract state, not
        # tree-internal state: a hand-built tokenizer may legitimately hold
        # it while with_kd_tree is False (nothing at encode time consumes it
        # without the tree).  It is fully restorable without coordinates, so
        # persist it faithfully instead of dropping it silently; the decode
        # side refuses the mirror-image inconsistency (coordinates without a
        # tree), which no encoder here can produce.
        hot_coordinates = None
        hot_locations = (
            None
            if tokenizer.hot_locations is None
            else [_require_str(loc, "hot location") for loc in tokenizer.hot_locations]
        )
    return {
        "vocab": _encode_vocab(tokenizer.vocab),
        "web_grid": _encode_grid(tokenizer.web_grid),
        "gps_boundary": _encode_boundary(tokenizer.boundary),
        "with_kd_tree": _as_bool(tokenizer.with_kd_tree, "with_kd_tree"),
        "hot_locations": hot_locations,
        "hot_coordinates": hot_coordinates,
        "unknown_loc_tag": _require_str(tokenizer.unknown_loc_tag, "unknown_loc_tag"),
    }


def _require_str(value: Any, what: str) -> str:
    """Return ``value`` when it is a ``str``, raise a descriptive error otherwise."""
    if not isinstance(value, str):
        raise ValueError(
            f"{what} must be a str, got {value!r} of type {type(value).__name__}"
        )
    return value


def _decode_t2vec(payload: Any, cls: type) -> Any:
    expected = {
        "vocab",
        "web_grid",
        "gps_boundary",
        "with_kd_tree",
        "hot_locations",
        "hot_coordinates",
        "unknown_loc_tag",
    }
    _check_payload_keys(payload, expected)
    with_kd_tree = _as_bool(payload["with_kd_tree"], "with_kd_tree")
    hot_locations = payload["hot_locations"]
    hot_coordinates = payload["hot_coordinates"]
    unknown_loc_tag = _require_str(payload["unknown_loc_tag"], "unknown_loc_tag")
    kdtree = None
    if with_kd_tree:
        if not isinstance(hot_locations, list) or not isinstance(hot_coordinates, list):
            raise ValueError(
                "with_kd_tree is True but hot_locations / hot_coordinates are "
                "missing from the payload"
            )
        if len(hot_locations) != len(hot_coordinates):
            raise ValueError(
                f"hot_locations has {len(hot_locations)} entries but "
                f"hot_coordinates has {len(hot_coordinates)}"
            )
        hot_locations = [_require_str(loc, "hot location") for loc in hot_locations]
        # Rebuilt, never serialized: sklearn is imported lazily so plain
        # vocab-only loads never pay for it.
        from sklearn.neighbors import KDTree

        coords = []
        for point in hot_coordinates:
            if not isinstance(point, (list, tuple)) or len(point) != 2:
                raise ValueError(
                    f"hot coordinate must be an [x, y] pair, got {point!r}"
                )
            coords.append(
                [
                    _as_float(point[0], "hot coordinate"),
                    _as_float(point[1], "hot coordinate"),
                ]
            )
        kdtree = KDTree(coords, leaf_size=2)
    else:
        # A hand-written document cannot pair coordinates with a tree-less
        # tokenizer: hot_coordinates exist only to rebuild the tree, so this
        # combination is inconsistent state (no encoder writes it).  Without
        # a tree, hot_locations may still be carried (faithful roundtrip of a
        # hand-built tokenizer) but must be a list of strings.
        if hot_coordinates is not None:
            raise ValueError(
                "hot_coordinates are present while with_kd_tree is False; the "
                "JSON format writes coordinates only to rebuild the KD-Tree"
            )
        if hot_locations is not None:
            if not isinstance(hot_locations, list):
                raise ValueError(
                    f"hot_locations must be null or a list of strings, got {hot_locations!r}"
                )
            hot_locations = [_require_str(loc, "hot location") for loc in hot_locations]
    tokenizer = cls(
        web_grid=_decode_grid(payload["web_grid"]),
        gps_boundary=_decode_boundary(payload["gps_boundary"]),
        vocab=_decode_vocab(payload["vocab"]),
        with_kd_tree=with_kd_tree,
        hot_locations=hot_locations,
        kdtree=kdtree,
    )
    # Preserved verbatim (the legacy pickle did): the tag is constructor-fixed
    # in ``__init__``, so a customized out-of-boundary tag is restored here.
    tokenizer.unknown_loc_tag = unknown_loc_tag
    return tokenizer


def _encode_trajcl(tokenizer: Any) -> Dict[str, Any]:
    return {
        "vocab": _encode_vocab(tokenizer.vocab),
        "web_grid": _encode_grid(tokenizer.web_grid),
    }


def _decode_trajcl(payload: Any, cls: type) -> Any:
    _check_payload_keys(payload, {"vocab", "web_grid"})
    return cls(
        web_grid=_decode_grid(payload["web_grid"]),
        vocab=_decode_vocab(payload["vocab"]),
    )


def _encode_bucketizer(bucketizer: Any) -> Dict[str, Any]:
    return {
        "lower_bound": _as_number(bucketizer.lower_bound, "bucketizer lower_bound"),
        "upper_bound": _as_number(bucketizer.upper_bound, "bucketizer upper_bound"),
        "num_buckets": _as_int(bucketizer.num_buckets, "bucketizer num_buckets"),
    }


def _decode_bucketizer(payload: Any, cls: type) -> Any:
    _check_payload_keys(payload, {"lower_bound", "upper_bound", "num_buckets"})
    lower_bound = _as_number(payload["lower_bound"], "bucketizer lower_bound")
    upper_bound = _as_number(payload["upper_bound"], "bucketizer upper_bound")
    num_buckets = _as_int(payload["num_buckets"], "bucketizer num_buckets")
    # Decode-side validation of the constructor inputs: a hand-written
    # document with num_buckets <= 0 would raise ZeroDivisionError inside the
    # constructor, and inverted/degenerate bounds would build a silently
    # broken bucketizer (negative or zero bucket_size).
    if num_buckets < 1:
        raise ValueError(
            f"bucketizer num_buckets must be an integer >= 1, got {num_buckets}"
        )
    if not lower_bound < upper_bound:
        raise ValueError(
            "bucketizer bounds must satisfy lower_bound < upper_bound, got "
            f"lower_bound={lower_bound!r}, upper_bound={upper_bound!r}"
        )
    return cls(
        lower_bound=lower_bound,
        upper_bound=upper_bound,
        num_buckets=num_buckets,
    )


def _check_payload_keys(payload: Any, expected: set) -> None:
    """Validate that ``payload`` is a dict holding exactly ``expected`` keys."""
    if not isinstance(payload, dict):
        raise ValueError(f"payload must be a JSON object, got {payload!r}")
    extra = set(payload) - expected
    missing = expected - set(payload)
    if extra or missing:
        raise ValueError(
            f"payload keys do not match the schema: extra {sorted(extra)}, "
            f"missing {sorted(missing)}"
        )


#: Special-token ids and ``id2token`` are rebuilt by ``AbstractTokenizer.__init__``.
_VOCAB_DERIVED_STATE = ("id2token", "_bos", "_eos", "_unk", "_pad", "_mask")

#: Per-class persisted-state contracts, keyed by ``"<module>.<class>"``.
#: New tokenizer attributes must be added here (and encoded/decoded) before
#: they can be persisted; :meth:`_Codec.check` rejects any deviation.
CODECS: Dict[str, _Codec] = {
    "trajdl.tokenizers.simple.SimpleTokenizer": _Codec(
        persisted=("vocab",),
        transient=(),
        derived=_VOCAB_DERIVED_STATE,
        encode=_encode_vocab_only,
        decode=_decode_vocab_only,
    ),
    "trajdl.tokenizers.locseq.LocSeqTokenizer": _Codec(
        persisted=("vocab",),
        transient=(),
        derived=_VOCAB_DERIVED_STATE,
        encode=_encode_vocab_only,
        decode=_decode_vocab_only,
    ),
    "trajdl.tokenizers.t2vec.T2VECTokenizer": _Codec(
        persisted=(
            "vocab",
            "web_grid",
            "boundary",
            "with_kd_tree",
            "hot_locations",
            "kdtree",
            "unknown_loc_tag",
        ),
        transient=("nearest_hot_map",),
        derived=_VOCAB_DERIVED_STATE,
        encode=_encode_t2vec,
        decode=_decode_t2vec,
    ),
    "trajdl.tokenizers.trajcl.TrajCLTokenizer": _Codec(
        persisted=("vocab", "web_grid"),
        transient=("_oov_warned",),
        derived=_VOCAB_DERIVED_STATE,
        encode=_encode_trajcl,
        decode=_decode_trajcl,
    ),
    "trajdl.tokenizers.bucketizers.Bucketizer": _Codec(
        persisted=("_lower_bound", "_upper_bound", "_num_buckets"),
        transient=(),
        derived=("bucket_size",),
        encode=_encode_bucketizer,
        decode=_decode_bucketizer,
    ),
}

#: Old module paths that persisted documents may still carry, mapped onto the
#: module that now defines the class.  Documents written before a module move
#: pin the old path in their ``module`` key (see the "Module relocations"
#: section of the module docstring); :func:`_resolve_class` remaps through this
#: table instead of refusing the file.  ``Bucketizer`` moved out of the
#: ambiguous ``tokenizers.slot`` package to ``tokenizers.bucketizers``
#: on 2026-12-04.
RELOCATED_MODULES: Dict[str, str] = {
    "trajdl.tokenizers.slot": "trajdl.tokenizers.bucketizers",
}


def _class_key(cls: type) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


def _resolve_class(module_name: Any, class_name: Any, origin: str) -> type:
    """Resolve and authorize the class named by a document (never trust the file)."""
    from .abstract import AbstractTokenizer
    from .bucketizers import Bucketizer

    if not isinstance(module_name, str) or not module_name.startswith("trajdl."):
        raise ValueError(
            f"{origin}: 'module' must be a module inside the trajdl package, "
            f"got {module_name!r}; refusing to import arbitrary classes from a "
            "tokenizer file"
        )
    if not isinstance(class_name, str) or not class_name.isidentifier():
        raise ValueError(
            f"{origin}: 'class' must be a plain identifier, got {class_name!r}"
        )
    # Documents pin the module path they were written against; remap modules
    # that have since moved (RELOCATED_MODULES) before importing.
    module_name = RELOCATED_MODULES.get(module_name, module_name)
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise ValueError(
            f"{origin}: cannot import module {module_name!r}: {exc}"
        ) from exc
    cls = getattr(module, class_name, None)
    if not isinstance(cls, type) or not issubclass(
        cls, (AbstractTokenizer, Bucketizer)
    ):
        raise ValueError(
            f"{origin}: {module_name}.{class_name} is not an AbstractTokenizer "
            "or Bucketizer subclass; refusing to construct it"
        )
    return cls


def _encode_document(obj: Any) -> Dict[str, Any]:
    cls = type(obj)
    key = _class_key(cls)
    codec = CODECS.get(key)
    if codec is None:
        raise ValueError(
            f"{cls.__name__} has no JSON codec in "
            "trajdl.tokenizers.serialization.CODECS; register its "
            "persisted-state contract before saving"
        )
    codec.check(obj)
    return {
        FORMAT_KEY: FORMAT_NAME,
        "schema_version": SCHEMA_VERSION,
        "module": cls.__module__,
        "class": cls.__qualname__,
        "payload": codec.encode(obj),
    }


def _decode_document(doc: Any, origin: str) -> Any:
    if not isinstance(doc, dict):
        raise ValueError(
            f"{origin}: tokenizer document must be a JSON object, got {type(doc).__name__}"
        )
    if doc.get(FORMAT_KEY) != FORMAT_NAME:
        raise ValueError(
            f"{origin}: not a TrajDL tokenizer file (format marker is "
            f"{doc.get(FORMAT_KEY)!r}, expected {FORMAT_NAME!r})"
        )
    version = doc.get("schema_version")
    if not isinstance(version, int) or isinstance(version, bool):
        raise ValueError(
            f"{origin}: 'schema_version' must be an integer, got {version!r}"
        )
    if version > SCHEMA_VERSION:
        raise ValueError(
            f"{origin}: schema_version {version} is newer than this TrajDL "
            f"version supports ({SCHEMA_VERSION}); upgrade TrajDL"
        )
    if version < SCHEMA_VERSION:
        raise ValueError(
            f"{origin}: schema_version {version} is no longer supported "
            f"(this build writes {SCHEMA_VERSION})"
        )
    cls = _resolve_class(doc.get("module"), doc.get("class"), origin)
    codec = CODECS.get(_class_key(cls))
    if codec is None:
        raise ValueError(
            f"{origin}: {doc['module']}.{doc['class']} has no JSON codec in "
            "trajdl.tokenizers.serialization.CODECS and cannot be loaded"
        )
    return codec.decode(doc.get("payload"), cls)


def dumps_tokenizer(obj: Any) -> str:
    """Serialize a tokenizer / bucketizer to the TrajDL tokenizers JSON document.

    Parameters
    ----------
    obj : Any
        An :class:`~trajdl.tokenizers.abstract.AbstractTokenizer` subclass
        instance or a :class:`~trajdl.tokenizers.bucketizers.Bucketizer`.

    Returns
    -------
    str
        The JSON document text (open, human-inspectable; no pickle).

    Raises
    ------
    ValueError
        If the object's class has no registered codec, its state deviates from
        its persisted-state contract, or any value is not JSON-representable
        under the documented encoding rules.
    """
    return json.dumps(_encode_document(obj), ensure_ascii=False, allow_nan=False)


def loads_tokenizer(
    data: bytes, origin: str = "", allow_legacy_pickle: bool = False
) -> Any:
    """Deserialize tokenizers-package bytes written by :func:`dumps_tokenizer`.

    Content sniffing routes by the leading byte: ``{`` is parsed as the JSON
    document; anything else is treated as a **legacy pickle** and refused by
    default, because unpickling executes arbitrary code embedded in the file
    and the type gate below can only run after that code has executed.  The
    payload is only handed to :func:`pickle.loads` after an explicit opt-in:
    ``allow_legacy_pickle=True`` or the environment variable
    ``TRAJDL_ALLOW_LEGACY_TOKENIZER_PICKLE=1``.  On the granted path a
    :class:`DeprecationWarning` is emitted *before* the payload executes and
    the loaded object must still pass the type gate; this face is scheduled
    for removal.

    Parameters
    ----------
    data : bytes
        Raw file content.
    origin : str, optional
        File path used in error and warning messages, by default "".
    allow_legacy_pickle : bool, optional
        Opt in to unpickling a non-JSON file despite code execution risk,
        by default False (refuse).

    Returns
    -------
    Any
        The reconstructed tokenizer or bucketizer instance.

    Raises
    ------
    ValueError
        If the content is not valid JSON in the TrajDL tokenizer schema and
        the legacy pickle path is refused or unreadable, or the document
        names a class outside the authorized tokenizers classes.
    """
    if not isinstance(data, (bytes, bytearray)):
        raise TypeError(f"tokenizer data must be bytes, got {type(data).__name__}")
    origin = origin or "tokenizer file"
    if not data.strip():
        raise ValueError(f"{origin}: empty tokenizer file")
    if data.lstrip().startswith(b"{"):
        try:
            doc = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"{origin}: looks like a TrajDL tokenizer JSON file but is not "
                f"valid JSON: {exc}"
            ) from exc
        return _decode_document(doc, origin)

    # Non-JSON container: decision first, execution never without it.
    if not _legacy_pickle_granted(allow_legacy_pickle):
        raise ValueError(
            f"{origin}: legacy pickle tokenizer files are refused by default; "
            "unpickling executes arbitrary code embedded in the file (the "
            "type gate below can only run after that code has already "
            "executed). Re-save the tokenizer with save_pretrained()/save() "
            "to produce the JSON format, or load this file despite the risk "
            f"by passing allow_legacy_pickle=True or setting the environment "
            f"variable {LEGACY_PICKLE_ENV_VAR}=1"
        )
    warnings.warn(
        f"loading {origin} via the legacy pickle format executes arbitrary "
        "code from the file and is deprecated; re-save the tokenizer with "
        "save_pretrained()/save() to produce the JSON format",
        DeprecationWarning,
        stacklevel=2,
    )
    try:
        obj = pickle.loads(data)
    except Exception as exc:  # noqa: BLE001 - re-raised as a clear ValueError
        raise ValueError(
            f"{origin}: neither a TrajDL tokenizer JSON file nor a readable "
            f"legacy pickle file: {exc}"
        ) from exc
    if not isinstance(obj, _authorized_classes()):
        raise ValueError(
            f"{origin}: legacy pickle does not hold an AbstractTokenizer or "
            f"Bucketizer instance (got {type(obj).__name__})"
        )
    return obj


def _authorized_classes() -> Tuple[type, ...]:
    from .abstract import AbstractTokenizer
    from .bucketizers import Bucketizer

    return (AbstractTokenizer, Bucketizer)
