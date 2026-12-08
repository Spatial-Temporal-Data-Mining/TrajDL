// Copyright 2024 All authors of TrajDL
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

use pyo3::{PyResult, exceptions::PyValueError, pyfunction};
use pyo3_stub_gen_derive::gen_stub_pyfunction;

use crate::spatial::distance;

/// Great-circle distance between two WGS84 points via the haversine formula
///
/// Parameters
/// ----------
/// lng1: float
///     Longitude of the first point, in degrees
///
/// lat1: float
///     Latitude of the first point, in degrees
///
/// lng2: float
///     Longitude of the second point, in degrees
///
/// lat2: float
///     Latitude of the second point, in degrees
///
/// radius_km: float, optional
///     Sphere radius in kilometers, default 6371.0 (mean Earth radius)
///
/// Returns
/// ----------
/// float
///     The great-circle distance in kilometers
#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(signature = (lng1, lat1, lng2, lat2, radius_km=6371.0))]
pub fn haversine_km(lng1: f64, lat1: f64, lng2: f64, lat2: f64, radius_km: f64) -> f64 {
    distance::haversine_km(lng1, lat1, lng2, lat2, radius_km)
}

/// Consecutive point-to-point distance (km) and time deltas of a trajectory
///
/// Used for feature construction (e.g. STLSTM / GMVSAE): for each consecutive
/// pair of points, computes the haversine distance and the timestamp difference.
///
/// Parameters
/// ----------
/// coords: list[tuple[float, float]]
///     ``(lng, lat)`` pairs in degrees, one per point
///
/// timestamps: list[int]
///     One timestamp per point; must have the same length as ``coords``
///
/// radius_km: float, optional
///     Sphere radius in kilometers, default 6371.0 (mean Earth radius)
///
/// zero_first: bool, optional
///     If True (default), the outputs have the same length as the input and
///     the first element of each is 0.0; element ``i > 0`` describes the step
///     from point ``i-1`` to point ``i``. If False, the outputs have length
///     ``len(coords) - 1`` and element ``i`` describes the step from point
///     ``i`` to point ``i+1``.
///
/// Returns
/// ----------
/// tuple[list[float], list[float]]
///     ``(dists, dts)``: consecutive distances in kilometers and consecutive
///     timestamp differences. Empty input yields two empty lists.
///
/// Raises
/// ------
/// ValueError
///     If ``coords`` and ``timestamps`` have different lengths
#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(signature = (coords, timestamps, radius_km=6371.0, zero_first=true))]
pub fn consecutive_deltas(
    coords: Vec<(f64, f64)>,
    timestamps: Vec<i64>,
    radius_km: f64,
    zero_first: bool,
) -> PyResult<(Vec<f64>, Vec<f64>)> {
    if coords.len() != timestamps.len() {
        return Err(PyValueError::new_err(format!(
            "coords and timestamps must have the same length, got {} and {}",
            coords.len(),
            timestamps.len()
        )));
    }
    Ok(distance::consecutive_deltas(
        &coords,
        &timestamps,
        radius_km,
        zero_first,
    ))
}
