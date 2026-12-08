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

"""Machine guard for the tale w2v asset-stage seed protocol.

The default tale w2v branch (``EMBED_IMPL=ns|hs`` with ``W2V_TRAINER=trajdl``)
runs the trajdl trainer via the overlay stack assembled by
``scripts/benchmark/tale/config_layers.sh``:

    configs/base.yaml + configs/city_${DATASET}_w2v.yaml + configs/w2v_${EMBED_IMPL}_pretrain.yaml

and deliberately does NOT consume ``ASSET_SEED``: the seed protocol for the w2v
asset stage IS the ``seed_everything: 42`` pin baked into the eight effective
(merged) w2v pretrain cell configs — 4 cities x ns/hs overlays layered on
``base.yaml`` (P3 overlay conversion; pre-conversion the pin lived in the
eight full-copy ``*_w2v_{ns,hs}_pretrain.yaml`` files).  A constant-42
asset layer across seeds is the declared protocol (the asset
invariant: asset randomness stays at 42 so the 5-seed mean±std never absorbs
data-side variance), so the numerics are compliant — the historical gap was
that the protocol existed only as yaml pins with no machine guard.

This test pins the declaration: every tale w2v pretrain merged cell must keep
the ``seed_everything: 42`` pin.  Editing a pin turns this red instead of
silently moving the 5-seed metric bands.
"""

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
# P3 overlay conversion: the w2v cell is base.yaml + city_<ds>_w2v.yaml +
# w2v_<impl>_pretrain.yaml merged (the same stack tale_cell_args assembles).
W2V_CITY_GLOB = "scripts/benchmark/tale/configs/city_*_w2v.yaml"
W2V_CONFIG_GLOB = "scripts/benchmark/tale/configs/w2v_*_pretrain.yaml"

# 4 cities (foursquare_{nyc,tky,jkt,ist}) x {ns, hs} trainer variants.
EXPECTED_CONFIG_COUNT = 8


class _MergedCell:
    """A merged cell's effective config dressed up as a yaml file view."""

    def __init__(self, name: str, data: dict):
        self.name = name
        self._data = data

    def read_text(self, encoding: str = "utf-8") -> str:
        return yaml.safe_dump(self._data, sort_keys=False)


def _deep_merge(base: dict, overlay: dict) -> dict:
    out = dict(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _w2v_pretrain_configs():
    cfgdir = REPO_ROOT / "scripts/benchmark/tale/configs"
    base_path = cfgdir / "base.yaml"
    if not base_path.is_file():
        return []
    base = yaml.safe_load(base_path.read_text(encoding="utf-8")) or {}
    cities = sorted(
        p.name[len("city_") : -len("_w2v.yaml")] for p in REPO_ROOT.glob(W2V_CITY_GLOB)
    )
    overlays = sorted(p.stem for p in REPO_ROOT.glob(W2V_CONFIG_GLOB))
    cells = []
    for overlay in overlays:
        overlay_data = (
            yaml.safe_load((cfgdir / f"{overlay}.yaml").read_text(encoding="utf-8"))
            or {}
        )
        for city in cities:
            city_data = (
                yaml.safe_load(
                    (cfgdir / f"city_{city}_w2v.yaml").read_text(encoding="utf-8")
                )
                or {}
            )
            merged = _deep_merge(_deep_merge(base, city_data), overlay_data)
            cells.append(_MergedCell(f"{city}_{overlay}.yaml", merged))
    return cells


def test_w2v_pretrain_config_set_is_complete():
    """Guard the sweep itself: all 8 city x {ns,hs} w2v yamls must exist."""
    configs = _w2v_pretrain_configs()
    assert len(configs) == EXPECTED_CONFIG_COUNT, (
        f"expected {EXPECTED_CONFIG_COUNT} w2v pretrain yamls under "
        f"scripts/benchmark/tale/configs/, found {len(configs)}: "
        f"{[p.name for p in configs]}"
    )


def test_w2v_pretrain_configs_pin_seed_everything_42():
    """Every w2v pretrain yaml pins ``seed_everything: 42`` (pins ARE the protocol).

    The tale run.sh w2v branch launches these configs without passing
    ``--seed_everything``, so the yaml pins are the only seed source for the
    w2v asset stage; the asset-stage protocol requires them to stay at 42.
    """
    offenders = []
    for config in _w2v_pretrain_configs():
        data = yaml.safe_load(config.read_text(encoding="utf-8"))
        seed = data.get("seed_everything") if isinstance(data, dict) else None
        if seed != 42:
            offenders.append(f"{config.name}: seed_everything={seed!r}")
    assert not offenders, (
        "tale w2v asset-stage seed protocol violated — the w2v asset layer "
        "must stay seeded at a constant 42 across seeds (the tale "
        "asset-layer invariant); offending config(s): " + "; ".join(offenders)
    )
