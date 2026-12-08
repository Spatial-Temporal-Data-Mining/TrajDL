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

use pyo3::{PyRef, PyResult, pyfunction};
use pyo3_stub_gen_derive::gen_stub_pyfunction;

use crate::{
    binding::{seq::container::PyLocSeq, spatial::grid::PySimpleGridSystem},
    ops,
};

/// Perturb a location sequence by shifting grid symbols to adjacent cells
///
/// For each symbol, with probability `prob` one of the 8 adjacent-cell offsets
/// (Moore neighborhood) is drawn uniformly and applied, scaled by `level`.
/// If the target cell falls outside the grid, the original symbol is kept.
/// `None` entries are passed through unchanged.
///
/// Parameters
/// ----------
/// seq: LocSeq
///     Location sequence of grid symbols (format ``"G_x_y"``)
///
/// grid: SimpleGridSystem
///     The grid system the symbols belong to
///
/// level: int
///     Positive multiplier applied to the drawn offset (>= 1)
///
/// prob: float
///     Per-symbol perturbation probability, in [0, 1].
///     0.0 returns the sequence unchanged without touching the RNG.
///
/// keep_endpoints: bool, optional
///     Whether the first and last elements are never perturbed, default True
///
/// Returns
/// ----------
/// LocSeq
///     The perturbed location sequence (same length as the input)
///
/// Note
/// ----
/// Uses the shared seedable RNG: call :func:`seed_augmentation_rng` first to
/// make the output reproducible.
#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(signature = (seq, grid, level, prob, keep_endpoints=true))]
pub fn perturb_locseq(
    seq: PyRef<'_, PyLocSeq>,
    grid: PyRef<'_, PySimpleGridSystem>,
    level: i64,
    prob: f64,
    keep_endpoints: bool,
) -> PyResult<PyLocSeq> {
    Ok(PyLocSeq(ops::grid_perturb::perturb_locseq(
        &seq.0,
        &grid.0,
        level,
        prob,
        keep_endpoints,
    )?))
}
