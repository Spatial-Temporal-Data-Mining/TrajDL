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

pub mod distort;
pub mod downsample;
pub mod grid_perturb;
pub mod simplify;

use itertools::{Either, Itertools};
use rand::{Rng, SeedableRng, rngs::StdRng};
use std::sync::{Mutex, OnceLock};

use crate::{
    err::TrajDLError,
    sequence::{base::SequenceMeta, point::container::Trajectory, traits::PointSequence},
    spatial::coord::CoordinateSystem,
};

static AUG_RNG: OnceLock<Mutex<StdRng>> = OnceLock::new();

fn aug_rng() -> &'static Mutex<StdRng> {
    AUG_RNG.get_or_init(|| Mutex::new(StdRng::from_os_rng()))
}

/// Seed the shared RNG used by trajectory augmentation ops
/// (`distort`, `downsampling`, `gaussian_distort`, `subset_trajectory`,
/// `mask_trajectory`, `random_subsample`, `truncated_gaussian_distort`,
/// `perturb_locseq`).
///
/// Calling this makes the augmentation sequence fully deterministic, so that
/// repeated training runs consume identical augmented views (mirroring the
/// original TrajCL protocol of seeding the global RNG) and evaluation
/// testset generation scripts produce identical outputs across runs.
pub fn seed_augmentation_rng(seed: u64) {
    *aug_rng().lock().unwrap() = StdRng::seed_from_u64(seed);
}

/// Serializes tests that reseed the process-global `AUG_RNG`, so that
/// `cargo test`'s default multithreaded runner cannot interleave another
/// test's op calls between a test's `seed_augmentation_rng` call and its
/// op calls.
#[cfg(test)]
pub(crate) static TEST_AUG_RNG_LOCK: Mutex<()> = Mutex::new(());

// =============================================================================
// Contract C3 metadata-fidelity helpers (used by every op below)
// =============================================================================

/// The complete index set `[start, start + len)` of a contiguous slice.
pub(crate) fn range_meta(start: usize, len: usize) -> Vec<usize> {
    (start..start + len).collect()
}

/// The indices kept by an op that retains every point (length-preserving ops
/// such as the distort family).
pub(crate) fn all_meta<T: PointSequence>(seq: &T) -> Result<SequenceMeta, TrajDLError> {
    seq.read_meta()
}

/// Build an op result from coordinates and the input sequence's metadata,
/// filtered by the op's retained-index set.
///
/// This is the single funnel through which all length-changing ops construct
/// their output, which is what proves the filtered `ts_seq` uses the SAME
/// index set that produced `coords` (contract C3): `entity_id` is copied, the
/// timestamps at the retained indices are kept in ascending order, and
/// `start_ts := ts_seq[0]` is enforced by [`Trajectory::with_meta`]. The
/// coordinate values themselves pass through untouched — metadata-only.
pub(crate) fn traj_with_meta<T: PointSequence>(
    seq: &T,
    coords: Vec<[f64; 2]>,
    indices: Vec<usize>,
) -> Result<Trajectory, TrajDLError> {
    let cs = seq.coord_system();
    traj_with_meta_cs(seq, coords, indices, cs)
}

/// [`traj_with_meta`] with an explicit output coordinate system — for the one
/// binding whose output geometry differs from the input's (the trajcl
/// converter returns WebMercator coordinates for a WGS84 input).
pub(crate) fn traj_with_meta_cs<T: PointSequence>(
    seq: &T,
    coords: Vec<[f64; 2]>,
    indices: Vec<usize>,
    cs: CoordinateSystem,
) -> Result<Trajectory, TrajDLError> {
    let meta = seq.read_meta()?;
    let ts_seq = match meta.ts_seq {
        Some(ts_seq) => {
            // A mis-aligned input (more points than timestamps) cannot be
            // filtered faithfully; fail loudly (ValueError) rather than
            // produce skewed metadata.
            if indices.iter().any(|&i| i >= ts_seq.len()) {
                return Err(TrajDLError::InvalidParams(format!(
                    "`seq` and `ts_seq` must have same length ({} points, {} timestamps)",
                    seq.len(),
                    ts_seq.len()
                )));
            }
            // Every op hands the funnel its retained indices in ascending
            // order (they are built by ascending iteration); the ts filter
            // must follow the SAME order as the coordinates, so a violation
            // is a bug, not something to silently re-sort.
            debug_assert!(
                indices.is_sorted(),
                "traj_with_meta requires ascending retained-index sets (got unsorted indices)"
            );
            Some(indices.iter().map(|&i| ts_seq[i]).collect::<Vec<i64>>())
        }
        None => None,
    };
    Trajectory::with_meta(
        coords,
        cs,
        SequenceMeta::from_ts_seq(meta.entity_id, meta.start_ts, ts_seq),
    )
}

pub use distort::{
    batch_downsample_and_distort, distort, distort_split_traj, downsample_and_distort,
    gaussian_distort, truncated_gaussian_distort,
};
pub use downsample::{downsample_split_traj, downsampling, random_subsample};
pub use grid_perturb::perturb_locseq;

/// Split the input trajectory into two sub-trajectories by the odd/even parity of the coordinate points' sequence indices.
///
/// Contract C3: both halves keep the input's `entity_id`, filter `ts_seq` by
/// their own parity index set, and re-anchor `start_ts := ts_seq[0]`.
pub fn split_trajectory_by_parity<T: PointSequence>(
    seq: &T,
) -> Result<(Trajectory, Trajectory), TrajDLError> {
    // 获取经纬度序列
    let vec = seq.to_vec();

    let (even_idx, odd_idx): (Vec<usize>, Vec<usize>) =
        vec.iter().enumerate().partition_map(|(idx, _)| {
            if idx % 2 == 0 {
                Either::Left(idx)
            } else {
                Either::Right(idx)
            }
        });

    let coords = |indices: &[usize]| -> Vec<[f64; 2]> { indices.iter().map(|&i| vec[i]).collect() };

    let even_traj = traj_with_meta(seq, coords(&even_idx), even_idx)?;
    let odd_traj = traj_with_meta(seq, coords(&odd_idx), odd_idx)?;
    Ok((even_traj, odd_traj))
}

/// Apply a function on two sub trajectories split by parity
///
/// This function splits the input trajectory into two sub-trajectories based on
/// even and odd indices, then applies the given function to both.
pub fn apply_to_split_traj_by_parity<T, F>(
    seq: &T,
    op_func: F,
) -> Result<(Trajectory, Trajectory), TrajDLError>
where
    T: PointSequence,
    F: Fn(Trajectory) -> Result<Trajectory, TrajDLError>,
{
    // Split by even and odd indices
    let (even_traj, odd_traj) = split_trajectory_by_parity(seq)?;

    // Apply function to both sub-trajectories
    Ok((op_func(even_traj)?, op_func(odd_traj)?))
}

/// Extract a continuous sub-trajectory from the input trajectory.
///
/// This function randomly selects a starting point and extracts a continuous
/// sub-trajectory of the specified ratio of the original length.
/// This is used in TrajCL for data augmentation.
///
/// # Parameters
/// ----------
/// * `seq` - The input trajectory
/// * `ratio` - The ratio of points to preserve (e.g., 0.7 means keep 70% of points)
///
/// # Returns
/// -------
/// * `Result<Trajectory, TrajDLError>` - A continuous sub-trajectory
pub fn subset_trajectory<T: PointSequence>(seq: &T, ratio: f64) -> Result<Trajectory, TrajDLError> {
    let num_points = seq.len();

    if num_points == 0 {
        return Err(TrajDLError::InvalidParams(
            "Cannot subset an empty trajectory".to_string(),
        ));
    }

    if !(0.0..=1.0).contains(&ratio) {
        return Err(TrajDLError::InvalidParams(
            "ratio must be between 0.0 and 1.0".to_string(),
        ));
    }

    // Calculate the number of points to keep
    let keep_len = ((num_points as f64) * ratio).floor() as usize;

    // If keep_len is 0, return at least 1 point
    let keep_len = keep_len.max(1);

    // If keep_len >= original length, return a copy
    if keep_len >= num_points {
        return seq.to_container();
    }

    // Randomly select a starting index
    let max_start_idx = num_points - keep_len;
    let start_idx = aug_rng().lock().unwrap().random_range(0..=max_start_idx);

    // Extract the sub-trajectory
    let result: Vec<[f64; 2]> = seq
        .iter_coords()
        .skip(start_idx)
        .take(keep_len)
        .map(|c| c.to_pair())
        .collect();

    // Contract C3: the metadata is filtered by the same contiguous index set
    // [start_idx, start_idx + keep_len) that produced the coordinates.
    Ok(traj_with_meta(
        seq,
        result,
        range_meta(start_idx, keep_len),
    )?)
}

/// Mask (remove) a specific ratio of points from the trajectory.
///
/// Unlike `downsampling` which uses probability-based removal, this function
/// removes exactly `ratio` fraction of points randomly selected.
/// This matches the TrajCL `mask` augmentation behavior.
///
/// # Parameters
/// ----------
/// * `seq` - The input trajectory
/// * `ratio` - The ratio of points to remove (e.g., 0.3 means remove 30% of points)
/// * `min_length` - Minimum length of the resulting trajectory (default: 2)
///
/// # Returns
/// -------
/// * `Result<Trajectory, TrajDLError>` - The masked trajectory
///
/// # Note
/// -----
/// This function does NOT guarantee keeping endpoints.
/// If the trajectory is too short, it will return the original trajectory.
pub fn mask_trajectory<T: PointSequence>(
    seq: &T,
    ratio: f64,
    min_length: usize,
) -> Result<Trajectory, TrajDLError> {
    let num_points = seq.len();

    if num_points == 0 {
        return Err(TrajDLError::InvalidParams(
            "Cannot mask an empty trajectory".to_string(),
        ));
    }

    if !(0.0..=1.0).contains(&ratio) {
        return Err(TrajDLError::InvalidParams(
            "ratio must be between 0.0 and 1.0".to_string(),
        ));
    }

    // Calculate number of points to remove
    let num_to_remove = ((num_points as f64) * ratio).floor() as usize;

    // Ensure minimum length
    let num_to_remove = num_to_remove.min(num_points.saturating_sub(min_length));

    // If nothing to remove, return a copy
    if num_to_remove == 0 {
        return seq.to_container();
    }

    // Randomly select indices to remove
    let mut indices: Vec<usize> = (0..num_points).collect();
    {
        let mut rng = aug_rng().lock().unwrap();

        // Fisher-Yates shuffle for the first num_to_remove positions
        for i in 0..num_to_remove {
            let j = rng.random_range(i..num_points);
            indices.swap(i, j);
        }
    }

    // The first num_to_remove indices are the ones to remove
    let remove_set: std::collections::HashSet<usize> =
        indices.into_iter().take(num_to_remove).collect();

    // Filter out the removed indices
    let result: Vec<[f64; 2]> = seq
        .iter_coords()
        .enumerate()
        .filter(|(idx, _)| !remove_set.contains(idx))
        .map(|(_, c)| c.to_pair())
        .collect();

    // Contract C3: ts_seq is filtered by exactly the retained-index set above.
    let retained: Vec<usize> = (0..num_points)
        .filter(|idx| !remove_set.contains(idx))
        .collect();
    Ok(traj_with_meta(seq, result, retained)?)
}

#[cfg(test)]
mod meta_fidelity_tests {
    //! Contract C3 / G7 coverage: ops must carry `entity_id` / `start_ts` /
    //! `ts_seq` through, length-changing ops must filter `ts_seq` with the
    //! SAME retained-index set, and `start_ts` must be re-anchored to
    //! `ts_seq[0]`. The metadata plumbing must not perturb coordinates,
    //! point counts or the RNG stream (numeric zero-impact).

    use super::*;
    use crate::ops::{distort, simplify::rdp};
    use crate::spatial::coord::CoordinateSystem;

    const ENTITY: &str = "vehicle-42";

    /// 20-point diagonal trajectory carrying full metadata.
    fn meta_traj() -> Trajectory {
        let seq: Vec<[f64; 2]> = (0..20)
            .map(|i| [113.544 + 0.001 * i as f64, 22.184 + 0.001 * i as f64])
            .collect();
        let ts: Vec<i64> = (0..20).map(|i| 1_700_000_000 + 30 * i).collect();
        Trajectory::with_meta(
            seq,
            CoordinateSystem::Wgs84,
            SequenceMeta {
                entity_id: Some(ENTITY.to_string()),
                start_ts: Some(1_700_000_000),
                ts_seq: Some(ts),
            },
        )
        .unwrap()
    }

    /// Same geometry without any metadata.
    fn plain_traj() -> Trajectory {
        Trajectory::from_vec(meta_traj().seq.clone(), CoordinateSystem::Wgs84)
    }

    fn input_ts(traj: &Trajectory) -> Vec<i64> {
        traj.meta.ts_seq.clone().unwrap()
    }

    /// C3 invariants of an op output: length invariant, `start_ts` re-anchor,
    /// `entity_id` copy, and that the timestamps equal the input timestamps at
    /// `retained` (the indices the test independently recomputes from the
    /// op's coordinate output).
    fn assert_c3(out: &Trajectory, input: &Trajectory, retained: &[usize]) {
        let out_ts = out.meta.ts_seq.as_ref().expect("op dropped ts_seq");
        assert_eq!(out_ts.len(), out.seq.len(), "len(ts_seq) != len(seq)");
        assert_eq!(out.meta.start_ts, Some(out_ts[0]), "start_ts != ts_seq[0]");
        assert_eq!(
            out.meta.entity_id.as_deref(),
            Some(ENTITY),
            "entity_id lost"
        );
        let in_ts = input_ts(input);
        let expected: Vec<i64> = retained.iter().map(|&i| in_ts[i]).collect();
        assert_eq!(
            out_ts, &expected,
            "ts_seq not filtered by the retained indices"
        );
    }

    /// Indices of the input points matching the op's output points in order.
    fn retained_indices(out: &Trajectory, input: &Trajectory) -> Vec<usize> {
        out.to_vec()
            .iter()
            .map(|p| {
                input
                    .seq
                    .iter()
                    .position(|q| q == p)
                    .expect("output point not found in input")
            })
            .collect()
    }

    fn locked<T>(f: impl FnOnce() -> T) -> T {
        let _serial = crate::ops::TEST_AUG_RNG_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        f()
    }

    /// Length-preserving op: full metadata copy, start_ts re-anchored (already
    /// ts_seq[0] on the input), coordinates still distorted (op intact).
    #[test]
    fn distort_preserves_meta_and_distorts_coords() {
        locked(|| {
            let traj = meta_traj();
            seed_augmentation_rng(7);
            let out = distort(&traj, 0.5, 50.0).unwrap();
            assert_eq!(out.len(), traj.len());
            assert_c3(&out, &traj, &(0..traj.len()).collect::<Vec<_>>());
            assert_ne!(
                out.to_vec(),
                traj.to_vec(),
                "distort must still move points"
            );
        })
    }

    /// Length-changing op: filtered ts_seq aligns with the retained points.
    #[test]
    fn downsampling_filters_ts_seq_by_retained_indices() {
        locked(|| {
            let traj = meta_traj();
            seed_augmentation_rng(11);
            let out = downsampling(&traj, 0.3, true, false, 0).unwrap();
            let retained = retained_indices(&out, &traj);
            assert!(out.len() < traj.len(), "test needs a shorter output");
            assert_eq!(retained[0], 0, "keep_endpoints must keep the first point");
            assert_c3(&out, &traj, &retained);
        })
    }

    /// When the op drops the first point, start_ts moves to the new first ts.
    #[test]
    fn subset_trajectory_reanchors_start_ts() {
        locked(|| {
            let traj = meta_traj();
            seed_augmentation_rng(5);
            let out = subset_trajectory(&traj, 0.5).unwrap();
            let retained = retained_indices(&out, &traj);
            assert!(retained[0] > 0, "test needs the first point dropped");
            assert_c3(&out, &traj, &retained);
            assert_eq!(
                out.meta.start_ts,
                Some(input_ts(&traj)[retained[0]]),
                "start_ts must follow the retained first point"
            );
        })
    }

    #[test]
    fn mask_trajectory_filters_ts_seq() {
        locked(|| {
            let traj = meta_traj();
            seed_augmentation_rng(3);
            let out = mask_trajectory(&traj, 0.3, 2).unwrap();
            let retained = retained_indices(&out, &traj);
            assert!(out.len() < traj.len());
            assert_c3(&out, &traj, &retained);
        })
    }

    #[test]
    fn random_subsample_filters_ts_seq() {
        locked(|| {
            let traj = meta_traj();
            seed_augmentation_rng(13);
            let out = random_subsample(&traj, 0.25).unwrap();
            let retained = retained_indices(&out, &traj);
            assert!(out.len() < traj.len());
            assert_c3(&out, &traj, &retained);
        })
    }

    /// Length-changing simplify op: ts_seq filtered by the RDP retained set.
    #[test]
    fn rdp_filters_ts_seq_by_retained_points() {
        let traj = meta_traj();
        // Collinear points: any epsilon > 0 simplifies to the two endpoints.
        let out = rdp(&traj, 1.0).unwrap();
        assert_eq!(out.seq, vec![traj.seq[0], traj.seq[traj.len() - 1]]);
        assert_c3(&out, &traj, &[0, traj.len() - 1]);
    }

    /// Both parity halves keep their own filtered timestamps.
    #[test]
    fn split_by_parity_filters_ts_seq_per_half() {
        let traj = meta_traj();
        let (even, odd) = split_trajectory_by_parity(&traj).unwrap();
        let in_ts = input_ts(&traj);
        let even_idx: Vec<usize> = (0..traj.len()).step_by(2).collect();
        let odd_idx: Vec<usize> = (1..traj.len()).step_by(2).collect();
        assert_c3(&even, &traj, &even_idx);
        assert_c3(&odd, &traj, &odd_idx);
        assert_eq!(
            even.meta.ts_seq.clone().unwrap(),
            in_ts.iter().step_by(2).copied().collect::<Vec<_>>()
        );
        assert_eq!(
            odd.meta.ts_seq.clone().unwrap(),
            in_ts[1..].iter().step_by(2).copied().collect::<Vec<_>>()
        );
    }

    /// ts_seq absent: kept absent, original start_ts preserved (no information
    /// to recompute from), entity_id still carried.
    #[test]
    fn missing_ts_seq_stays_missing_start_ts_preserved() {
        // These ops consume the global augmentation RNG; serialize against the
        // other determinism tests like every sibling in this module (the flake
        // the P2-D3 review traced to this file was this test running unlocked).
        locked(|| {
            let traj = Trajectory::with_meta(
                meta_traj().seq.clone(),
                CoordinateSystem::Wgs84,
                SequenceMeta {
                    entity_id: Some(ENTITY.to_string()),
                    start_ts: Some(1_234),
                    ts_seq: None,
                },
            )
            .unwrap();
            for out in [
                subset_trajectory(&traj, 0.5),
                mask_trajectory(&traj, 0.3, 2),
                random_subsample(&traj, 0.25),
                downsampling(&traj, 0.3, true, false, 0),
                distort(&traj, 0.5, 50.0),
                rdp(&traj, 1.0),
            ] {
                let out = out.unwrap();
                assert!(out.meta.ts_seq.is_none(), "ts_seq must stay absent");
                assert_eq!(out.meta.start_ts, Some(1_234), "start_ts must be preserved");
                assert_eq!(out.meta.entity_id.as_deref(), Some(ENTITY));
            }
        });
    }

    /// Numeric zero-impact: identical seeds must produce identical coordinate
    /// streams whether or not the input carries metadata (the meta plumbing
    /// consumes no RNG and touches no coordinate).
    #[test]
    fn metadata_plumbing_does_not_perturb_rng_or_coords() {
        locked(|| {
            let plain = plain_traj();
            let meta = meta_traj();
            for seed in [1u64, 2, 3] {
                seed_augmentation_rng(seed);
                let a = downsampling(&plain, 0.3, true, false, 0).unwrap();
                seed_augmentation_rng(seed);
                let b = downsampling(&meta, 0.3, true, false, 0).unwrap();
                assert_eq!(
                    a.to_vec(),
                    b.to_vec(),
                    "downsampling coords changed by meta plumbing"
                );

                seed_augmentation_rng(seed);
                let a = distort(&plain, 0.5, 50.0).unwrap();
                seed_augmentation_rng(seed);
                let b = distort(&meta, 0.5, 50.0).unwrap();
                assert_eq!(
                    a.to_vec(),
                    b.to_vec(),
                    "distort coords changed by meta plumbing"
                );

                seed_augmentation_rng(seed);
                let a = random_subsample(&plain, 0.4).unwrap();
                seed_augmentation_rng(seed);
                let b = random_subsample(&meta, 0.4).unwrap();
                assert_eq!(a.to_vec(), b.to_vec(), "random_subsample coords changed");

                seed_augmentation_rng(seed);
                let a = subset_trajectory(&plain, 0.6).unwrap();
                seed_augmentation_rng(seed);
                let b = subset_trajectory(&meta, 0.6).unwrap();
                assert_eq!(a.to_vec(), b.to_vec(), "subset_trajectory coords changed");

                seed_augmentation_rng(seed);
                let a = mask_trajectory(&plain, 0.2, 2).unwrap();
                seed_augmentation_rng(seed);
                let b = mask_trajectory(&meta, 0.2, 2).unwrap();
                assert_eq!(a.to_vec(), b.to_vec(), "mask_trajectory coords changed");
            }
            assert_eq!(
                rdp(&plain, 1.0).unwrap().to_vec(),
                rdp(&meta, 1.0).unwrap().to_vec(),
                "rdp coords changed by meta plumbing"
            );
        })
    }

    /// G7 at the op boundary: a mis-aligned input (more points than
    /// timestamps) must fail with InvalidParams (ValueError on the Python
    /// side), never produce skewed metadata.
    #[test]
    fn misaligned_input_ts_seq_is_rejected_by_ops() {
        let mut traj = plain_traj();
        traj.meta.ts_seq = Some(vec![0; 3]);
        traj.meta.entity_id = Some(ENTITY.to_string());
        assert!(traj.validate().is_err());
        assert!(matches!(
            traj_with_meta(&traj, traj.seq.clone(), vec![0, 1]),
            Err(TrajDLError::InvalidParams(_))
        ));
    }

    /// The shared constructor enforces the length invariant and the
    /// start_ts := ts_seq[0] rule.
    #[test]
    fn with_meta_enforces_invariants() {
        let seq = vec![[0.0, 0.0], [1.0, 1.0]];
        assert!(
            Trajectory::with_meta(
                seq.clone(),
                CoordinateSystem::Wgs84,
                SequenceMeta {
                    entity_id: None,
                    start_ts: None,
                    ts_seq: Some(vec![1, 2, 3]),
                },
            )
            .is_err()
        );
        let t = Trajectory::with_meta(
            seq.clone(),
            CoordinateSystem::Wgs84,
            SequenceMeta {
                entity_id: None,
                start_ts: Some(999),
                ts_seq: Some(vec![5, 6]),
            },
        )
        .unwrap();
        assert_eq!(
            t.meta.start_ts,
            Some(5),
            "start_ts must be re-anchored to ts_seq[0]"
        );
    }
}
