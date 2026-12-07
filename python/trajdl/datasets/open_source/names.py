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

"""Dataset-name constants — the single source of truth for the cache-wire names.

Every value in this module is **wire format**, not a display label: a
``dataset_name`` value names the download file directory
(``<cache root>/<dataset_name>``), the table cache directory
(``cache_<dataset_name>/``), the legacy flat-cache filenames, and the
``dataset_name`` key of the sidecar ``meta.json``; the shared cache-directory
constant is likewise a directory name users already have on disk.  Under the
cache-wire contract these values are frozen: changing one silently orphans
every cache built by earlier releases (integrity pins would miss and
re-download/rebuild under the new name), so a value may only ever change
together with an explicit migration path decided up front — in practice:
never.  The byte-identity of these literals to the pre-constants releases is
part of the wire freeze; the compliance suite additionally pins that no other
file on the wire face may spell a ``dataset_name`` string literal at all, so
this module stays the only place a wire name is written down.

Dataset classes reference these constants as their ``dataset_name`` dataclass
defaults (and ``_TIST2015Dataset`` the shared cache-dir constant); the two
unnamed raw-base classes deliberately keep the empty default.
"""

from typing import Final

# dataset_name values — byte-frozen wire identities (one constant per dataset)
GOWALLA: Final[str] = "gowalla"
PORTO: Final[str] = "porto"
FOURSQUARE_NYC: Final[str] = "foursquare_nyc"
FOURSQUARE_TKY: Final[str] = "foursquare_tky"
FOURSQUARE_JKT: Final[str] = "foursquare_jkt"
FOURSQUARE_IST: Final[str] = "foursquare_ist"
UNITE_CHENGDU: Final[str] = "unite_chengdu"
UNITE_XIAN: Final[str] = "unite_xian"
UNITE_CHENGDU_EMBEDDING: Final[str] = "unite_chengdu_embedding"
UNITE_XIAN_EMBEDDING: Final[str] = "unite_xian_embedding"
CTLE_PEK: Final[str] = "ctle_pek"
WORLDTRACE: Final[str] = "worldtrace"

# Directory name of the cache the two TIST2015 city datasets share (the
# underlying POI-enriched global dump is one artifact, so both cities consume
# one cache); also a wire identity, kept separate from any dataset_name value.
TIST2015_SHARED_CACHE_DIR: Final[str] = "cache_foursquare_tist2015"
