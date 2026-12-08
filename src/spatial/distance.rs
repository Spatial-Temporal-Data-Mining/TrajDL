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

/// Great-circle distance between two WGS84 points via the haversine formula
///
/// All angles are in degrees; the result is in the same unit as `radius_km`
/// (kilometers for the usual Earth radius 6371.0).
pub fn haversine_km(lng1: f64, lat1: f64, lng2: f64, lat2: f64, radius_km: f64) -> f64 {
    let (p1, p2) = (lat1.to_radians(), lat2.to_radians());
    let dp = p2 - p1;
    let dl = (lng2 - lng1).to_radians();
    let a = (dp / 2.0).sin().powi(2) + p1.cos() * p2.cos() * (dl / 2.0).sin().powi(2);
    2.0 * radius_km * a.sqrt().asin()
}

/// Consecutive point-to-point distance (km) and time deltas of a trajectory
///
/// `coords` holds `(lng, lat)` pairs in degrees; `timestamps` holds one
/// timestamp per point (same length as `coords`).
///
/// With `zero_first = true` the outputs have the same length as the input:
/// element 0 is `(0.0, 0.0)` and element `i > 0` is
/// `(haversine(p[i-1], p[i]), ts[i] - ts[i-1])`.
/// With `zero_first = false` the outputs have length `n - 1`: element `i` is
/// `(haversine(p[i], p[i+1]), ts[i+1] - ts[i])`.
/// Empty input yields empty outputs in both modes.
pub fn consecutive_deltas(
    coords: &[(f64, f64)],
    timestamps: &[i64],
    radius_km: f64,
    zero_first: bool,
) -> (Vec<f64>, Vec<f64>) {
    debug_assert_eq!(coords.len(), timestamps.len());

    let n = coords.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }

    let mut dists = Vec::with_capacity(if zero_first { n } else { n - 1 });
    let mut dts = Vec::with_capacity(if zero_first { n } else { n - 1 });

    if zero_first {
        dists.push(0.0);
        dts.push(0.0);
    }

    for i in 1..n {
        let (lng1, lat1) = coords[i - 1];
        let (lng2, lat2) = coords[i];
        dists.push(haversine_km(lng1, lat1, lng2, lat2, radius_km));
        dts.push((timestamps[i] - timestamps[i - 1]) as f64);
    }

    (dists, dts)
}

#[cfg(test)]
mod tests {
    use super::{consecutive_deltas, haversine_km};

    #[test]
    fn test_haversine_zero() {
        assert_eq!(haversine_km(10.0, 20.0, 10.0, 20.0, 6371.0), 0.0);
    }

    #[test]
    fn test_haversine_known() {
        // Porto -> Lisbon: ~275 km
        let d = haversine_km(-8.61, 41.15, -9.14, 38.72, 6371.0);
        assert!((270.0..280.0).contains(&d), "d = {d}");
    }

    #[test]
    fn test_haversine_symmetric_and_radius_scaling() {
        let d1 = haversine_km(-8.6, 41.1, -8.5, 41.2, 6371.0);
        let d2 = haversine_km(-8.5, 41.2, -8.6, 41.1, 6371.0);
        assert!((d1 - d2).abs() < 1e-12);
        let d3 = haversine_km(-8.6, 41.1, -8.5, 41.2, 2.0 * 6371.0);
        assert!((d3 - 2.0 * d1).abs() < 1e-9);
    }

    #[test]
    fn test_consecutive_deltas_zero_first() {
        let coords = [(-8.6, 41.1), (-8.59, 41.11), (-8.58, 41.12)];
        let ts = [1000, 1015, 1030];
        let (dists, dts) = consecutive_deltas(&coords, &ts, 6371.0, true);
        assert_eq!(dists.len(), 3);
        assert_eq!(dts, vec![0.0, 15.0, 15.0]);
        assert_eq!(dists[0], 0.0);
        assert!(dists[1] > 0.0);
        assert!((dists[1] - haversine_km(-8.6, 41.1, -8.59, 41.11, 6371.0)).abs() < 1e-12);
    }

    #[test]
    fn test_consecutive_deltas_no_zero() {
        let coords = [(-8.6, 41.1), (-8.59, 41.11)];
        let ts = [1000, 1015];
        let (dists, dts) = consecutive_deltas(&coords, &ts, 6371.0, false);
        assert_eq!(dists.len(), 1);
        assert_eq!(dts, vec![15.0]);
        assert!(dists[0] > 0.0);
    }

    #[test]
    fn test_consecutive_deltas_empty() {
        for zero_first in [true, false] {
            let (dists, dts) = consecutive_deltas(&[], &[], 6371.0, zero_first);
            assert!(dists.is_empty());
            assert!(dts.is_empty());
        }
    }

    #[test]
    fn test_consecutive_deltas_single_point() {
        let coords = [(-8.6, 41.1)];
        let ts = [1000];
        let (dists, dts) = consecutive_deltas(&coords, &ts, 6371.0, true);
        assert_eq!(dists, vec![0.0]);
        assert_eq!(dts, vec![0.0]);
        let (dists, dts) = consecutive_deltas(&coords, &ts, 6371.0, false);
        assert!(dists.is_empty());
        assert!(dts.is_empty());
    }
}
