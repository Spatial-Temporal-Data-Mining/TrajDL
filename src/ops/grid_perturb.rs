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

use rand::Rng;

use crate::{
    err::TrajDLError,
    sequence::loc::container::LocSeq,
    spatial::{coord::GridCoord, grid::SimpleGridSystem},
};

/// The 8 adjacent-cell offsets (Moore neighborhood), in the canonical order
/// used to map a uniform draw over `0..8` to a neighboring cell.
const OFFSETS: [(i64, i64); 8] = [
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
];

/// Parse a grid symbol `"G_{grid_x}_{grid_y}"` and validate it against the grid.
///
/// Mirrors `UniformDegreeGridSystem::grid_symbol_to_grid_coord` semantics:
/// malformed symbols return `DataConvertionError`; well-formed symbols outside
/// the grid return `OutofIndex`.
fn parse_grid_symbol(grid: &SimpleGridSystem, grid_symbol: &str) -> Result<GridCoord, TrajDLError> {
    let malformed = || {
        TrajDLError::DataConvertionError(format!(
            "invalid grid symbol {:?}, expected \"G_{{grid_x}}_{{grid_y}}\"",
            grid_symbol
        ))
    };
    let rest = grid_symbol.strip_prefix("G_").ok_or_else(malformed)?;
    let (gx, gy) = rest.split_once('_').ok_or_else(malformed)?;
    let grid_coord = GridCoord {
        grid_x: gx.parse().map_err(|_| malformed())?,
        grid_y: gy.parse().map_err(|_| malformed())?,
    };
    if !grid.in_boundary_by_grid_coordinate(&grid_coord) {
        return Err(TrajDLError::OutofIndex(format!(
            "grid symbol {} is outside the {}x{} grid",
            grid_symbol, grid.num_x_grids, grid.num_y_grids
        )));
    }
    Ok(grid_coord)
}

/// Perturb a location sequence by shifting grid symbols to adjacent cells.
///
/// For each symbol, with probability `prob` a uniform draw over the 8
/// Moore-neighborhood offsets is applied, scaled by `level`:
/// `new_x = x + dx * level`, `new_y = y + dy * level`. If the target cell is
/// outside the grid, the original symbol is kept (no clamping).
///
/// # Arguments
///
/// * `seq` - The input location sequence of grid symbols (`"G_x_y"`).
///   `None` entries are passed through unchanged and consume no RNG draws.
/// * `grid` - The grid system the symbols belong to.
/// * `level` - Positive multiplier applied to the drawn offset (>= 1).
/// * `prob` - Per-symbol perturbation probability in `[0.0, 1.0]`.
///   `0.0` is an identity fast path that never touches the RNG.
/// * `keep_endpoints` - If `true`, the first and last elements are never
///   perturbed (and consume no RNG draws).
///
/// # Returns
///
/// A new `LocSeq` with the same length as the input.
///
/// # Errors
///
/// * `TrajDLError::InvalidParams` if `prob` is outside `[0.0, 1.0]` or
///   `level < 1`.
/// * `TrajDLError::DataConvertionError` if a symbol is malformed.
/// * `TrajDLError::OutofIndex` if an input symbol lies outside the grid.
///
/// # Note
///
/// Uses the shared seeded RNG: call `seed_augmentation_rng(seed)` first to
/// make the output reproducible.
pub fn perturb_locseq(
    seq: &LocSeq,
    grid: &SimpleGridSystem,
    level: i64,
    prob: f64,
    keep_endpoints: bool,
) -> Result<LocSeq, TrajDLError> {
    if !(0.0..=1.0).contains(&prob) {
        return Err(TrajDLError::InvalidParams(
            "prob must be between 0.0 and 1.0".to_string(),
        ));
    }
    if level < 1 {
        return Err(TrajDLError::InvalidParams(
            "level must be a positive integer (>= 1)".to_string(),
        ));
    }

    let num_locs = seq.seq.len();

    // Identity fast paths: never lock the RNG.
    if prob == 0.0 || num_locs == 0 || (keep_endpoints && num_locs <= 2) {
        return Ok(seq.clone());
    }

    let mut rng = super::aug_rng().lock().unwrap();
    let mut new_seq: Vec<Option<String>> = Vec::with_capacity(num_locs);

    for (idx, symbol) in seq.iter_locs().enumerate() {
        let is_endpoint = idx == 0 || idx == num_locs - 1;
        let symbol = match symbol {
            Some(symbol) if !(keep_endpoints && is_endpoint) => symbol,
            // None entries and protected endpoints pass through unchanged.
            other => {
                new_seq.push(other);
                continue;
            }
        };

        let coord = parse_grid_symbol(grid, &symbol)?;

        if rng.random_range(0.0..1.0) < prob {
            let (dx, dy) = OFFSETS[rng.random_range(0..8)];
            let new_coord = GridCoord {
                grid_x: coord.grid_x + dx * level,
                grid_y: coord.grid_y + dy * level,
            };
            if grid.in_boundary_by_grid_coordinate(&new_coord) {
                new_seq.push(Some(new_coord.get_grid_symbol()));
            } else {
                // Out-of-bounds target: keep the original symbol.
                new_seq.push(Some(symbol));
            }
        } else {
            new_seq.push(Some(symbol));
        }
    }

    // Preserve the sequence metadata (entity_id, ts_seq, ...) like the
    // identity fast path does.
    Ok(LocSeq {
        meta: seq.meta.clone(),
        seq: new_seq,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::seed_augmentation_rng;
    use crate::spatial::{coord::Coordinate, region::RectangleBoundary};

    /// 5x5 grid over [0, 5] x [0, 5] with unit cells.
    fn make_grid() -> SimpleGridSystem {
        SimpleGridSystem::new(
            RectangleBoundary {
                min_point: Coordinate::Wgs84 { lng: 0.0, lat: 0.0 },
                max_point: Coordinate::Wgs84 { lng: 5.0, lat: 5.0 },
            },
            1.0,
            1.0,
        )
    }

    fn make_seq() -> LocSeq {
        LocSeq::from_vec(
            [
                "G_0_0", "G_1_0", "G_2_0", "G_3_0", "G_4_0", "G_0_1", "G_1_1", "G_2_1",
            ]
            .iter()
            .map(|s| Some(s.to_string()))
            .collect(),
        )
    }

    #[test]
    fn prob_zero_is_identity() {
        let _serial = crate::ops::TEST_AUG_RNG_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let seq = make_seq();
        let result = perturb_locseq(&seq, &make_grid(), 2, 0.0, true).unwrap();
        assert_eq!(result.seq, seq.seq);
    }

    #[test]
    fn same_seed_double_call_is_equal() {
        let _serial = crate::ops::TEST_AUG_RNG_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let seq = make_seq();
        let grid = make_grid();

        seed_augmentation_rng(42);
        let a = perturb_locseq(&seq, &grid, 2, 0.5, true).unwrap();
        seed_augmentation_rng(42);
        let b = perturb_locseq(&seq, &grid, 2, 0.5, true).unwrap();
        assert_eq!(a.seq, b.seq);
    }

    #[test]
    fn endpoints_preserved_and_all_in_bounds() {
        let _serial = crate::ops::TEST_AUG_RNG_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let seq = make_seq();
        let grid = make_grid();

        seed_augmentation_rng(42);
        let result = perturb_locseq(&seq, &grid, 3, 1.0, true).unwrap();
        assert_eq!(result.seq.len(), seq.seq.len());
        assert_eq!(result.seq[0], seq.seq[0]);
        assert_eq!(result.seq[seq.seq.len() - 1], seq.seq[seq.seq.len() - 1]);
        for symbol in result.seq.iter().flatten() {
            let coord = parse_grid_symbol(&grid, symbol).unwrap();
            assert!(grid.in_boundary_by_grid_coordinate(&coord));
        }
    }

    #[test]
    fn none_passthrough() {
        let _serial = crate::ops::TEST_AUG_RNG_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let seq = LocSeq::from_vec(vec![
            Some("G_0_0".to_string()),
            None,
            Some("G_2_2".to_string()),
            None,
            Some("G_4_4".to_string()),
        ]);
        seed_augmentation_rng(42);
        let result = perturb_locseq(&seq, &make_grid(), 1, 1.0, false).unwrap();
        assert_eq!(result.seq[1], None);
        assert_eq!(result.seq[3], None);
    }

    #[test]
    fn invalid_params_return_error() {
        let seq = make_seq();
        let grid = make_grid();
        assert!(matches!(
            perturb_locseq(&seq, &grid, 1, 1.5, true).unwrap_err(),
            TrajDLError::InvalidParams(_)
        ));
        assert!(matches!(
            perturb_locseq(&seq, &grid, 0, 0.5, true).unwrap_err(),
            TrajDLError::InvalidParams(_)
        ));
    }

    #[test]
    fn malformed_and_out_of_grid_symbols_error() {
        let _serial = crate::ops::TEST_AUG_RNG_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let grid = make_grid();
        let malformed = LocSeq::from_vec(vec![
            Some("G_0_0".to_string()),
            Some("bad_symbol".to_string()),
            Some("G_4_4".to_string()),
        ]);
        assert!(matches!(
            perturb_locseq(&malformed, &grid, 1, 1.0, false).unwrap_err(),
            TrajDLError::DataConvertionError(_)
        ));
        let outside = LocSeq::from_vec(vec![
            Some("G_0_0".to_string()),
            Some("G_9_9".to_string()),
            Some("G_4_4".to_string()),
        ]);
        assert!(matches!(
            perturb_locseq(&outside, &grid, 1, 1.0, false).unwrap_err(),
            TrajDLError::OutofIndex(_)
        ));
    }
}
