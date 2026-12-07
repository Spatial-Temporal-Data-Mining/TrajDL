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

# Provenance: attribution-only reimplementation of the coordinate transform in
# TransferTraj (https://github.com/wtl52656/TransferTraj, reference snapshot
# ``TransferTraj/data.py`` coord_transform_GPS_UTM); the upstream reference
# publishes no license, so no code is copied — the pyproj call semantics were
# re-expressed independently; registered in NOTICE.

"""GPS ↔ UTM coordinate transforms (an operator-level semantics-aligned port of the TransferTraj
source data.py: pyproj calls and zone handling aligned item by item at the operator level,
expression rewritten from the reference's operator semantics — the upstream publishes no
license, so no line is copied; the numerics are bit-for-bit identical, verified by the
parity unit tests).

Depending on pyproj's deprecated ``transform(Proj, Proj, x, y)`` API is deliberate:
bit-for-bit identity with the TransferTraj authors' public reference implementation
(the newer Transformer API is numerically
equivalent but its rounding path may differ). Proj objects are cached by (zone, origin)—Proj
construction is deterministic, so the cache changes no numerics; it only removes the overhead
of rebuilding Proj on every call as the source does.
"""

from functools import lru_cache

from pyproj import Proj, transform


@lru_cache(maxsize=16)
def _proj_pair(zone: int, origin_coord: str):
    if origin_coord == "latlong":
        origin = Proj(proj="latlong", datum="WGS84")
        dest = Proj(proj="utm", zone=zone, datum="WGS84")
    elif origin_coord == "utm":
        dest = Proj(proj="latlong", datum="WGS84")
        origin = Proj(proj="utm", zone=zone, datum="WGS84")
    else:
        raise NotImplementedError("coord type error")
    return origin, dest


def coord_transform_GPS_UTM(traj, UTM_region, origin_coord="latlong", dest_coord="utm"):
    """In-place transform between GPS (WGS84) and UTM coordinates.

    Parameters
    ----------
    traj : np.ndarray
        Coordinates with shape (..., 2), column order (x, y).
    UTM_region : int
        UTM zone number.
    origin_coord : str, optional
        Source coordinate system, ``'latlong'`` or ``'utm'`` (default
        ``'latlong'``).
    dest_coord : str, optional
        Ignored; kept for signature parity with the authors' reference
        implementation. The target system is always the dual of
        ``origin_coord`` (latlong ↔ utm).

    Returns
    -------
    np.ndarray
        The same array with transformed coordinates (mutated in place).
    """
    origin, dest = _proj_pair(int(UTM_region), origin_coord)

    if traj.ndim == 2:
        x_col, y_col = traj[:, 0], traj[:, 1]
    elif traj.ndim == 3:
        x_col, y_col = traj[:, :, 0], traj[:, :, 1]
    else:
        return traj
    easting, northing = transform(origin, dest, x_col, y_col)
    traj[..., 0] = easting
    traj[..., 1] = northing
    return traj
