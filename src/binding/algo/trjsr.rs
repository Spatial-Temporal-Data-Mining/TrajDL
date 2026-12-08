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

//! Python bindings for TrjSR algorithm functions.

use numpy::{PyArray1, PyArray2, PyArrayMethods};
use pyo3::{Bound, PyAny, Python, pyfunction};
use pyo3_stub_gen_derive::gen_stub_pyfunction;

use crate::{
    binding::seq::types::PyTrajectoryType, binding::spatial::region::PyRectangleBoundary,
    err::TrajDLError, sequence::traits::PointSequence, spatial::coord::CoordinateSystem,
};

/// Convert a trajectory to a grayscale image (2D numpy array).
///
/// This function replicates the TrjSR paper's rendering pipeline:
/// 1. Map each trajectory point (Web Mercator) to a grid cell
/// 2. Count how many times each cell is visited
/// 3. Assign grayscale intensity: ``min(105 + count * 50, 255)``
/// 4. Each cell occupies ``pixel_per_cell × pixel_per_cell`` pixels
///
/// The same function handles both HR and LR images — just pass
/// different ``img_width`` / ``img_height`` parameters.
///
/// Parameters
/// ----------
/// seq : Trajectory
///     Input trajectory. Must be in **Web Mercator** coordinate system.
/// boundary : RectangleBoundary
///     Region bounding box (Web Mercator coordinate system).
/// img_width : int
///     Output image width in pixels (HR: 324, LR: 162).
/// img_height : int
///     Output image height in pixels (HR: 256, LR: 128).
/// pixel_per_cell : int
///     Number of pixels per cell side (default: 2).
///
/// Returns
/// -------
/// numpy.ndarray
///     A ``uint8`` array of shape ``(img_height, img_width)``.
///     Background pixels are 0; visited cells have intensity
///     ``min(105 + visit_count * 50, 255)``.
///
/// Raises
/// ------
/// TrajDLError
///     If the trajectory is not in Web Mercator coordinate system,
///     or if ``pixel_per_cell`` is 0, or if image dimensions are
///     not evenly divisible by ``pixel_per_cell``.
#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(signature = (seq, boundary, img_width, img_height, pixel_per_cell=2))]
pub fn traj_to_image<'py>(
    py: Python<'py>,
    seq: &Bound<'py, PyAny>,
    boundary: &PyRectangleBoundary,
    img_width: usize,
    img_height: usize,
    pixel_per_cell: usize,
) -> Result<Bound<'py, PyArray2<u8>>, TrajDLError> {
    let seq = PyTrajectoryType::try_from(seq)?;

    // Validate coordinate system
    if seq.coord_system() != CoordinateSystem::WebMercator {
        return Err(TrajDLError::InvalidParams(
            "traj_to_image requires Web Mercator coordinates. \
             Convert with .to_web_mercator() first."
                .to_string(),
        ));
    }

    if pixel_per_cell == 0 {
        return Err(TrajDLError::InvalidParams(
            "pixel_per_cell must be > 0".to_string(),
        ));
    }

    if img_width % pixel_per_cell != 0 || img_height % pixel_per_cell != 0 {
        return Err(TrajDLError::InvalidParams(format!(
            "img_width ({}) and img_height ({}) must be divisible by pixel_per_cell ({})",
            img_width, img_height, pixel_per_cell
        )));
    }

    let coords: Vec<[f64; 2]> = seq.to_vec();
    let pixels = crate::algo::trjsr::render_traj_image(
        &coords,
        &boundary.0,
        img_width,
        img_height,
        pixel_per_cell,
    );

    // Wrap the flat pixel buffer into a 2D numpy array
    let flat = PyArray1::from_vec(py, pixels);
    let result = flat.reshape([img_height, img_width]).map_err(|e| {
        TrajDLError::InvalidParams(format!("Failed to reshape pixel buffer: {}", e))
    })?;

    Ok(result)
}
