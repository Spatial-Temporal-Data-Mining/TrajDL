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

//! TrjSR (Trajectory Super-Resolution) algorithm functions (pure Rust logic, no PyO3 dependency).
//!
//! Core rendering logic that converts trajectory coordinates into a grayscale
//! pixel buffer. The Python binding layer (`binding::algo::trjsr`) wraps this
//! to accept `Trajectory` objects and return `numpy` arrays.

use crate::spatial::region::RectangleBoundary;
use traj_dist_rs::traits::AsCoord;

/// Render trajectory coordinates into a flat grayscale pixel buffer.
///
/// This replicates the TrjSR paper's rendering pipeline:
/// 1. Map each coordinate to a grid cell
/// 2. Count how many times each cell is visited
/// 3. Assign grayscale intensity: `min(105 + count * 50, 255)`
/// 4. Each cell occupies `pixel_per_cell × pixel_per_cell` pixels
///
/// # Arguments
/// * `coords` - Slice of `[x, y]` coordinate pairs (Web Mercator)
/// * `boundary` - Region bounding box (Web Mercator)
/// * `img_width`, `img_height` - Output image dimensions in pixels
/// * `pixel_per_cell` - Pixels per cell side (must be > 0; dimensions must be divisible)
///
/// # Returns
/// A row-major `Vec<u8>` of length `img_height * img_width`.
///
/// # Panics
/// Panics if `pixel_per_cell` is 0 or dimensions are not divisible by it.
pub fn render_traj_image(
    coords: &[[f64; 2]],
    boundary: &RectangleBoundary,
    img_width: usize,
    img_height: usize,
    pixel_per_cell: usize,
) -> Vec<u8> {
    assert!(pixel_per_cell > 0, "pixel_per_cell must be > 0");
    assert!(
        img_width % pixel_per_cell == 0 && img_height % pixel_per_cell == 0,
        "img_width and img_height must be divisible by pixel_per_cell"
    );

    let num_cols = img_width / pixel_per_cell;
    let num_rows = img_height / pixel_per_cell;
    let min_x = boundary.min_point.x();
    let max_x = boundary.max_point.x();
    let min_y = boundary.min_point.y();
    let max_y = boundary.max_point.y();
    let x_range = max_x - min_x;
    let y_range = max_y - min_y;

    // Step 1 & 2: Map coordinates to cell IDs and count visits
    let mut cell_counts: Vec<u32> = vec![0; num_cols * num_rows];

    for coord in coords {
        let x = coord[0];
        let y = coord[1];

        let col = ((x - min_x) / x_range * num_cols as f64) as isize;
        let row = ((max_y - y) / y_range * num_rows as f64) as isize;

        // Skip out-of-bounds points (matching the official Python behaviour:
        // PIL's ImageDraw.rectangle silently ignores rectangles drawn outside
        // the image canvas, so out-of-grid points are effectively not rendered).
        if col < 0 || col >= num_cols as isize || row < 0 || row >= num_rows as isize {
            continue;
        }

        cell_counts[row as usize * num_cols + col as usize] += 1;
    }

    // Step 3 & 4: Render cells into pixel buffer
    let mut pixels = vec![0u8; img_height * img_width];

    for cell_idx in 0..cell_counts.len() {
        let count = cell_counts[cell_idx];
        if count == 0 {
            continue;
        }

        let grayscale = if count < 4 {
            (105 + count * 50) as u8
        } else {
            255u8
        };

        let cell_row = cell_idx / num_cols;
        let cell_col = cell_idx % num_cols;

        let pixel_row_start = cell_row * pixel_per_cell;
        let pixel_col_start = cell_col * pixel_per_cell;

        for dy in 0..pixel_per_cell {
            for dx in 0..pixel_per_cell {
                let py_row = pixel_row_start + dy;
                let py_col = pixel_col_start + dx;
                pixels[py_row * img_width + py_col] = grayscale;
            }
        }
    }

    pixels
}
