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

use numpy::{PyArray1, PyReadonlyArray2};
use pyo3::IntoPyObjectExt;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::pyclass;
use pyo3::types::PyTuple;
use pyo3_stub_gen_derive::gen_stub_pyclass;
use pyo3_stub_gen_derive::gen_stub_pymethods;
use traj_dist_rs::traits::AsCoord;

use crate::binding::seq::container::{PyTrajectory, pylist_to_trajectory};
use crate::binding::seq::types::PyTrajectoryType;
use crate::binding::spatial::region::PyRectangleBoundary;
use crate::err::TrajDLError;
use crate::sequence::traits::PointSequence;
use crate::spatial::coord::Coordinate;
use crate::spatial::coord::CoordinateSystem;
use crate::spatial::coord::GridCoord;
use crate::spatial::grid::SimpleGridSystem;
use crate::spatial::grid::UniformDegreeGridSystem;

#[gen_stub_pyclass]
#[pyclass(name = "SimpleGridSystem", module = "trajdl.trajdl_rust")]
pub struct PySimpleGridSystem(pub SimpleGridSystem);

#[gen_stub_pymethods]
#[pymethods]
impl PySimpleGridSystem {
    /// Constructor
    ///
    /// Parameters
    /// ----------
    /// boundary: RectangleBoundary
    ///     boundary
    ///
    /// step_x: f64
    ///     grid length along the x axis
    ///
    /// step_y: f64
    ///     grid length along the y axis
    ///
    /// column_major: bool
    ///     Whether to compute cell_id in column-major order. Defaults to False (row-major).
    ///     Row-major: cell_id = grid_y * num_x_grids + grid_x
    ///     Column-major: cell_id = grid_x * num_y_grids + grid_y
    ///
    /// Returns
    /// ----------
    /// PySimpleGridSystem
    ///     grid system
    #[new]
    #[pyo3(signature = (boundary, step_x, step_y, column_major = false))]
    fn new(boundary: PyRectangleBoundary, step_x: f64, step_y: f64, column_major: bool) -> Self {
        Self::_internal_from_py(boundary, step_x, step_y, column_major)
    }

    #[staticmethod]
    #[pyo3(signature = (boundary, step_x, step_y, column_major = false))]
    fn _internal_from_py(
        boundary: PyRectangleBoundary,
        step_x: f64,
        step_y: f64,
        column_major: bool,
    ) -> Self {
        Self(SimpleGridSystem::with_column_major(
            boundary.0,
            step_x,
            step_y,
            column_major,
        ))
    }

    /// Build a grid from a boundary with cell sizes given in kilometers
    ///
    /// Follows the gmvsae benchmark convention: ``step_y = height_km / 110.574`` and
    /// ``step_x = width_km / 111.320 / 0.99974``. Cell counts use **floor+1** semantics:
    /// ``num = floor(span / step) + 1``, so an exactly-integer span yields one extra cell
    /// (unlike the constructor, which uses ``ceil``). The grid is row-major.
    ///
    /// Parameters
    /// ----------
    /// boundary: RectangleBoundary
    ///     boundary of the grid (degree space)
    ///
    /// height_km: float
    ///     cell height in kilometers (maps to ``step_y``)
    ///
    /// width_km: float
    ///     cell width in kilometers (maps to ``step_x``)
    ///
    /// Returns
    /// ----------
    /// SimpleGridSystem
    ///     grid system with ``column_major=False``
    #[staticmethod]
    fn from_km(boundary: PyRectangleBoundary, height_km: f64, width_km: f64) -> Self {
        Self(SimpleGridSystem::from_km(boundary.0, height_km, width_km))
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let args = (
            PyRectangleBoundary(self.0.boundary),
            self.0.step_x,
            self.0.step_y,
            self.0.column_major,
        )
            .into_py_any(py)?
            .into_bound(py);
        let constructor = py.get_type::<Self>().getattr("_internal_from_py")?;
        Ok(PyTuple::new(py, [constructor, args])?)
    }

    #[getter]
    fn get_column_major(&self) -> bool {
        self.0.column_major
    }

    #[getter]
    fn get_step_x(&self) -> f64 {
        self.0.step_x
    }

    #[getter]
    fn get_step_y(&self) -> f64 {
        self.0.step_y
    }

    #[getter]
    fn get_min_x(&self) -> f64 {
        self.0.min_x
    }

    #[getter]
    fn get_min_y(&self) -> f64 {
        self.0.min_y
    }

    #[getter]
    fn get_max_x(&self) -> f64 {
        self.0.max_x
    }

    #[getter]
    fn get_max_y(&self) -> f64 {
        self.0.max_y
    }

    #[getter]
    fn get_num_x_grids(&self) -> i64 {
        self.0.num_x_grids
    }

    #[getter]
    fn get_num_y_grids(&self) -> i64 {
        self.0.num_y_grids
    }

    #[getter]
    fn get_boundary(&self) -> PyRectangleBoundary {
        PyRectangleBoundary(self.0.boundary)
    }

    fn __len__(&self) -> usize {
        self.0.len()
    }

    fn __repr__(&self) -> PyResult<String> {
        Ok(format!(
            "PySimpleGridSystem(boundary={:?}, step_x={}, step_y={})",
            self.0.boundary, self.0.step_x, self.0.step_y
        ))
    }

    pub fn in_boundary(&self, coord: &Coordinate) -> bool {
        self.0.in_boundary(coord)
    }

    pub fn in_boundary_seq(&self, seq: &Bound<'_, PyAny>) -> PyResult<Vec<bool>> {
        Ok(self.0.in_boundary_seq(&PyTrajectoryType::try_from(seq)?))
    }

    /// Locate the grid id by grid coordinate
    ///
    /// Parameters
    /// ----------
    /// grid_coord: GridCoord
    ///     grid coordinate
    ///
    /// Returns
    /// ----------
    /// int
    ///     grid id
    pub fn locate_by_grid_coordinate(&self, grid_coord: &GridCoord) -> i64 {
        self.0.locate_by_grid_coordinate(grid_coord)
    }

    /// Convert a longitude/latitude coordinate into a grid coordinate
    ///
    /// Parameters
    /// ----------
    /// coord: Coordinate
    ///     coordinate
    ///
    /// Returns
    /// ----------
    /// GridCoord
    ///     grid coordinate
    pub fn transform_coord_into_grid_coord(&self, coord: &Coordinate) -> GridCoord {
        self.0.transform_coord_into_grid_coord(coord)
    }

    /// Convert a longitude/latitude coordinate into the grid's token symbol
    ///
    /// Converts the coordinate into a grid coordinate, then generates the corresponding token symbol (format "G_{grid_x}_{grid_y}").
    ///
    /// Parameters
    /// ----------
    /// coord: Coordinate
    ///     longitude/latitude coordinate
    ///
    /// Returns
    /// ----------
    /// str
    ///     the grid's grid symbol, format "G_{grid_x}_{grid_y}"
    pub fn coord_to_grid_symbol(&self, coord: &Coordinate) -> String {
        self.0
            .transform_coord_into_grid_coord(coord)
            .get_grid_symbol()
    }

    /// Convert a longitude/latitude sequence into a grid-coordinate sequence
    ///
    /// Parameters
    /// ----------
    /// seq: Trajectory
    ///     trajectory sequence
    ///
    /// Returns
    /// ----------
    /// List[GridCoord]
    ///     grid coordinate that each longitude/latitude coordinate is converted into
    pub fn transform_coord_into_grid_coord_seq(
        &self,
        seq: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<GridCoord>> {
        Ok(self
            .0
            .transform_coord_into_grid_coord_seq(&PyTrajectoryType::try_from(seq)?)?)
    }

    /// Convert a longitude/latitude coordinate into a grid id
    ///
    /// Parameters
    /// ----------
    /// coord: Coordinate
    ///     coordinate
    ///
    /// Returns
    /// ----------
    /// int
    ///     grid id
    pub fn locate_in_grid(&self, coord: &Coordinate) -> i64 {
        self.0.locate_in_grid(coord)
    }

    /// Convert a longitude/latitude sequence into grid ids (single-trajectory version)
    ///
    /// Parameters
    /// ----------
    /// seq: Trajectory
    ///     trajectory sequence
    ///
    /// unk_loc: Optional[int]
    ///     Optional grid id used when a longitude/latitude point falls outside the region. If no value is passed (`None`), the value computed by the grid system is used (which may be negative)
    ///
    /// Returns
    /// ----------
    /// List[List[int]]
    ///     grid id that each longitude/latitude coordinate is converted into
    #[pyo3(signature = (seq, unk_loc = None))]
    pub fn locate_in_grid_seq(
        &self,
        seq: &Bound<'_, PyAny>,
        unk_loc: Option<i64>,
    ) -> PyResult<Vec<i64>> {
        Ok(self
            .0
            .locate_in_grid_seq(&PyTrajectoryType::try_from(seq)?, unk_loc))
    }

    /// Check whether a grid coordinate lies inside the region
    ///
    /// Parameters
    /// ----------
    /// grid_coord: GridCoord
    ///     grid coordinate to check
    ///
    /// Returns
    /// ----------
    /// bool
    ///     whether the grid coordinate lies inside the region
    pub fn in_boundary_by_grid_coordinate(&self, grid_coord: &GridCoord) -> bool {
        self.0.in_boundary_by_grid_coordinate(grid_coord)
    }

    /// Convert a grid id into a grid coordinate
    ///
    /// Parameters
    /// ----------
    /// loc: str
    ///     grid id
    ///
    /// Returns
    /// ----------
    /// GridCoord
    ///     grid coordinate
    pub fn to_grid_coordinate(&self, loc: &str) -> PyResult<GridCoord> {
        let cell_id = loc
            .parse::<i64>()
            .map_err(|e| TrajDLError::DataConvertionError(e.to_string()))?;

        Ok(self.0.to_grid_coordinate(cell_id)?)
    }

    /// Convert a grid coordinate into the centroid coordinate of that grid
    ///
    /// Parameters
    /// ----------
    /// grid_coord: GridCoord
    ///     grid coordinate
    ///
    /// Returns
    /// ----------
    /// Coordinate
    ///     coordinate of the grid centroid
    pub fn grid_coord_to_centroid_point(&self, grid_coord: &GridCoord) -> Coordinate {
        self.0.grid_coord_to_centroid_point(grid_coord)
    }

    /// Convert a group of grid symbols into their grid centroid coordinates
    ///
    /// A grid symbol has the format "G_{grid_x}_{grid_y}"; this method parses it into a grid coordinate,
    /// then computes and returns the centroid coordinate of that grid.
    ///
    /// Parameters
    /// ----------
    /// grid_symbols: List[str]
    ///     list of grid symbols, each element in the format "G_{grid_x}_{grid_y}"
    ///
    /// Returns
    /// ----------
    /// List[Coordinate]
    ///     list of corresponding grid centroid coordinates
    fn grid_symbols_to_centroid_coords(&self, grid_symbols: Vec<String>) -> Vec<Coordinate> {
        self.0.grid_symbols_to_centroid_coords(&grid_symbols)
    }

    /// Convert one grid symbol into its grid centroid coordinate
    ///
    /// A grid symbol has the format "G_{grid_x}_{grid_y}"; this method parses it into a grid coordinate,
    /// then computes and returns the centroid coordinate of that grid.
    ///
    /// Parameters
    /// ----------
    /// grid_symbol: str
    ///     grid symbol, format "G_{grid_x}_{grid_y}"
    ///
    /// Returns
    /// ----------
    /// Coordinate
    ///     the corresponding grid centroid coordinate
    fn grid_symbol_to_centroid_coord(&self, grid_symbol: String) -> Coordinate {
        self.0.grid_symbol_to_centroid_coord(grid_symbol)
    }

    /// Enumerate all grid symbols in the grid system, producing a token id sequence
    /// exactly identical to ``locate_by_grid_coordinate`` according to the current ``column_major`` setting.
    ///
    /// The return value is a ``List[Tuple[str, int]]`` in enumeration order:
    ///   - ``column_major=True`` (column-major): outer ``i_x ∈ [0, num_x)``, inner
    ///     ``i_y ∈ [0, num_y)``, the id of the ``k``-th element equals ``i_x * num_y + i_y == k``.
    ///   - ``column_major=False`` (row-major): outer ``i_y ∈ [0, num_y)``, inner
    ///     ``i_x ∈ [0, num_x)``, the id of the ``k``-th element equals ``i_y * num_x + i_x == k``.
    ///
    /// This method guarantees: length equals ``num_x_grids * num_y_grids``; ids
    /// ``0..num_x_grids * num_y_grids`` are contiguous with no gaps; ids match
    /// ``locate_by_grid_coordinate(GridCoord{grid_x, grid_y})`` exactly;
    /// symbols and ids are aligned in both directions. The Python side can directly do ``dict(grid.enumerate_grid_symbols())``
    /// to obtain an ordered ``Dict[str, int]`` to feed into the tokenizer vocabulary.
    ///
    /// Returns
    /// ----------
    /// List[Tuple[str, int]]
    ///     ``(grid_symbol, token_id)`` list, length equals ``num_x_grids * num_y_grids``.
    pub fn enumerate_grid_symbols(&self) -> Vec<(String, i64)> {
        self.0.enumerate_grid_symbols()
    }

    /// Enumerate all adjacent cell id pairs (8-neighborhood, each unordered pair once)
    ///
    /// Four segments are emitted in order: vertical ``(x, y) -> (x, y+1)``, horizontal
    /// ``(x, y) -> (x+1, y)``, diagonal ``(x, y) -> (x+1, y+1)`` and anti-diagonal
    /// ``(x, y) -> (x+1, y-1)``. Ids follow the current ``column_major`` setting via
    /// :meth:`locate_by_grid_coordinate`. For an ``nx x ny`` grid the count is
    /// ``nx*(ny-1) + ny*(nx-1) + 2*(nx-1)*(ny-1)``; pairs are unique and never self-loops.
    ///
    /// Returns
    /// ----------
    /// List[Tuple[int, int]]
    ///     adjacent ``(cell_id_a, cell_id_b)`` pairs
    pub fn adjacent_cell_pairs(&self) -> Vec<(i64, i64)> {
        self.0.adjacent_cell_pairs()
    }

    fn __getstate__(&self) -> PyResult<Vec<u8>> {
        Ok(bincode::serialize(&self.0)
            .map_err(|e| TrajDLError::DataConvertionError(e.to_string()))?)
    }

    fn __setstate__(&mut self, state: Vec<u8>) -> PyResult<()> {
        self.0 = bincode::deserialize(&state)
            .map_err(|e| TrajDLError::DataConvertionError(e.to_string()))?;
        Ok(())
    }
}

/// Uniform degree-space grid system (the UniTE basis).
///
/// Same member names and shapes as :class:`SimpleGridSystem`; the differences are in the binning:
/// ``num = ceil(span / delta)`` cells per axis and ``idx = clip(ceil((v - min) / span * num) - 1,
/// 0, num - 1)``, so a point exactly on an inner cell edge goes to the lower cell and points
/// outside the boundary are clipped into the edge cells (there is no out-of-grid id). Cell ids are
/// row-major ``grid_y * num_x_grids + grid_x``, bit-for-bit identical to UniTE ``project_to_grid``.
///
/// The grid lives in degree space: the boundary and every coordinate / sequence passed in must be
/// WGS84, anything else raises ``ValueError``.
#[gen_stub_pyclass]
#[pyclass(name = "UniformDegreeGridSystem", module = "trajdl.trajdl_rust")]
pub struct PyUniformDegreeGridSystem(pub UniformDegreeGridSystem);

/// Reject non-WGS84 coordinates (the uniform grid is defined in degree space).
fn ensure_wgs84_coord(coord: &Coordinate) -> Result<(), TrajDLError> {
    match coord {
        Coordinate::Wgs84 { .. } => Ok(()),
        Coordinate::WebMercator { .. } => Err(TrajDLError::InvalidCoordinateSystem(
            CoordinateSystem::Wgs84,
            CoordinateSystem::WebMercator,
        )),
    }
}

/// Extract a WGS84 point sequence; a Python ``list[[x, y]]`` is validated element by element here
/// so malformed input raises instead of panicking during iteration.
fn extract_wgs84_seq<'py>(seq: &Bound<'py, PyAny>) -> PyResult<PyTrajectoryType<'py>> {
    let seq = match PyTrajectoryType::try_from(seq)? {
        PyTrajectoryType::Py(list) => PyTrajectoryType::Container(PyTrajectory(
            pylist_to_trajectory(&list, CoordinateSystem::Wgs84)?,
        )),
        other => other,
    };
    let coord_system = seq.coord_system();
    if coord_system != CoordinateSystem::Wgs84 {
        return Err(
            TrajDLError::InvalidCoordinateSystem(CoordinateSystem::Wgs84, coord_system).into(),
        );
    }
    Ok(seq)
}

#[gen_stub_pymethods]
#[pymethods]
impl PyUniformDegreeGridSystem {
    /// Constructor
    ///
    /// Parameters
    /// ----------
    /// boundary: RectangleBoundary
    ///     WGS84 boundary of the grid (UniTE fits it from the data min/max)
    ///
    /// delta: float
    ///     grid step in degrees (0.0015 on the UniTE basis); ``num = ceil(span / delta)`` per axis
    ///
    /// Raises
    /// ----------
    /// ValueError
    ///     if ``delta`` is not a positive finite number, the bounds are not finite, ``max <= min``
    ///     on either axis, or the boundary is not WGS84
    #[new]
    fn new(boundary: PyRectangleBoundary, delta: f64) -> PyResult<Self> {
        Self::_internal_from_py(boundary, delta)
    }

    #[staticmethod]
    fn _internal_from_py(boundary: PyRectangleBoundary, delta: f64) -> PyResult<Self> {
        Ok(Self(UniformDegreeGridSystem::from_boundary(
            &boundary.0,
            delta,
        )?))
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let args = (PyRectangleBoundary(self.0.boundary()), self.0.delta)
            .into_py_any(py)?
            .into_bound(py);
        let constructor = py.get_type::<Self>().getattr("_internal_from_py")?;
        Ok(PyTuple::new(py, [constructor, args])?)
    }

    #[getter]
    fn get_boundary(&self) -> PyRectangleBoundary {
        PyRectangleBoundary(self.0.boundary())
    }

    #[getter]
    fn get_delta(&self) -> f64 {
        self.0.delta
    }

    #[getter]
    fn get_min_x(&self) -> f64 {
        self.0.min_x
    }

    #[getter]
    fn get_max_x(&self) -> f64 {
        self.0.max_x
    }

    #[getter]
    fn get_min_y(&self) -> f64 {
        self.0.min_y
    }

    #[getter]
    fn get_max_y(&self) -> f64 {
        self.0.max_y
    }

    #[getter]
    fn get_num_x_grids(&self) -> i64 {
        self.0.num_x_grids
    }

    #[getter]
    fn get_num_y_grids(&self) -> i64 {
        self.0.num_y_grids
    }

    fn __len__(&self) -> usize {
        self.0.len()
    }

    fn __repr__(&self) -> PyResult<String> {
        Ok(format!(
            "PyUniformDegreeGridSystem(boundary={:?}, delta={}, num_x_grids={}, num_y_grids={})",
            self.0.boundary(),
            self.0.delta,
            self.0.num_x_grids,
            self.0.num_y_grids
        ))
    }

    /// Check whether a coordinate lies inside the boundary.
    ///
    /// Closed interval on both axes: ``min <= v <= max``. This differs from the half-open
    /// ``RectangleBoundary.in_boundary``, because under the clip semantics a point on the max edge
    /// belongs to the last cell.
    ///
    /// Parameters
    /// ----------
    /// coord: Coordinate
    ///     WGS84 coordinate
    ///
    /// Returns
    /// ----------
    /// bool
    ///     whether the coordinate lies inside the closed boundary
    ///
    /// Raises
    /// ----------
    /// ValueError
    ///     if the coordinate is not WGS84
    pub fn in_boundary(&self, coord: &Coordinate) -> PyResult<bool> {
        ensure_wgs84_coord(coord)?;
        Ok(self.0.in_bounds(coord.x(), coord.y()))
    }

    /// Element-wise :meth:`in_boundary` over a point sequence.
    ///
    /// Parameters
    /// ----------
    /// seq: Trajectory | TrajectoryView | List[List[float]]
    ///     WGS84 point sequence (a Python list is treated as WGS84)
    ///
    /// Returns
    /// ----------
    /// List[bool]
    ///     closed-boundary membership of each point
    pub fn in_boundary_seq(&self, seq: &Bound<'_, PyAny>) -> PyResult<Vec<bool>> {
        let seq = extract_wgs84_seq(seq)?;
        Ok(seq
            .iter_coords()
            .map(|c| self.0.in_bounds(c.x(), c.y()))
            .collect())
    }

    /// Locate the cell id by grid coordinate (``grid_y * num_x_grids + grid_x``)
    ///
    /// Parameters
    /// ----------
    /// grid_coord: GridCoord
    ///     grid coordinate
    ///
    /// Returns
    /// ----------
    /// int
    ///     cell id
    pub fn locate_by_grid_coordinate(&self, grid_coord: &GridCoord) -> i64 {
        self.0.locate_by_grid_coordinate(grid_coord)
    }

    /// Convert a coordinate into a grid coordinate (clipped into the grid)
    ///
    /// Parameters
    /// ----------
    /// coord: Coordinate
    ///     WGS84 coordinate
    ///
    /// Returns
    /// ----------
    /// GridCoord
    ///     grid coordinate; points outside the boundary are clipped into the edge cells
    pub fn transform_coord_into_grid_coord(&self, coord: &Coordinate) -> PyResult<GridCoord> {
        ensure_wgs84_coord(coord)?;
        Ok(self.0.transform_coord_into_grid_coord(coord.x(), coord.y()))
    }

    /// Convert a coordinate into the grid symbol ``"G_{grid_x}_{grid_y}"``
    ///
    /// Parameters
    /// ----------
    /// coord: Coordinate
    ///     WGS84 coordinate
    ///
    /// Returns
    /// ----------
    /// str
    ///     grid symbol of the (clipped) cell
    pub fn coord_to_grid_symbol(&self, coord: &Coordinate) -> PyResult<String> {
        Ok(self
            .transform_coord_into_grid_coord(coord)?
            .get_grid_symbol())
    }

    /// Convert a point sequence into grid coordinates (clipped into the grid)
    ///
    /// Parameters
    /// ----------
    /// seq: Trajectory | TrajectoryView | List[List[float]]
    ///     WGS84 point sequence (a Python list is treated as WGS84)
    ///
    /// Returns
    /// ----------
    /// List[GridCoord]
    ///     grid coordinate of each point
    pub fn transform_coord_into_grid_coord_seq(
        &self,
        seq: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<GridCoord>> {
        let seq = extract_wgs84_seq(seq)?;
        Ok(seq
            .iter_coords()
            .map(|c| self.0.transform_coord_into_grid_coord(c.x(), c.y()))
            .collect())
    }

    /// Convert a coordinate into a cell id
    ///
    /// Parameters
    /// ----------
    /// coord: Coordinate
    ///     WGS84 coordinate
    ///
    /// Returns
    /// ----------
    /// int
    ///     cell id ``grid_y * num_x_grids + grid_x``; points outside the boundary are clipped into
    ///     the edge cells, so the id is always in ``range(len(self))``
    pub fn locate_in_grid(&self, coord: &Coordinate) -> PyResult<i64> {
        ensure_wgs84_coord(coord)?;
        Ok(self.0.locate_in_grid(coord.x(), coord.y()))
    }

    /// Convert a point sequence into cell ids
    ///
    /// There is no ``unk_loc``: under the clip semantics every point maps to a cell of the grid.
    ///
    /// Parameters
    /// ----------
    /// seq: Trajectory | TrajectoryView | List[List[float]]
    ///     WGS84 point sequence (a Python list is treated as WGS84)
    ///
    /// Returns
    /// ----------
    /// List[int]
    ///     cell id of each point
    pub fn locate_in_grid_seq(&self, seq: &Bound<'_, PyAny>) -> PyResult<Vec<i64>> {
        let seq = extract_wgs84_seq(seq)?;
        Ok(seq
            .iter_coords()
            .map(|c| self.0.locate_in_grid(c.x(), c.y()))
            .collect())
    }

    /// Batch locating: ``(N, 2)`` float64 array of ``[lng, lat]`` rows → ``(N,)`` int64 cell ids.
    ///
    /// The array is read in place (any strides); the coordinates are taken as WGS84. Same
    /// clip semantics as :meth:`locate_in_grid`.
    ///
    /// Parameters
    /// ----------
    /// coords: numpy.ndarray[float64]
    ///     shape ``(N, 2)``, columns ``[lng, lat]``
    ///
    /// Returns
    /// ----------
    /// numpy.ndarray[int64]
    ///     shape ``(N,)``, cell ids
    ///
    /// Raises
    /// ----------
    /// ValueError
    ///     if the second dimension is not 2
    /// TypeError
    ///     if ``coords`` is not a 2-D float64 array
    pub fn locate_in_grid_batch<'py>(
        &self,
        py: Python<'py>,
        coords: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let view = coords.as_array();
        if view.ncols() != 2 {
            return Err(PyValueError::new_err(format!(
                "coords must have shape (N, 2), got {:?}",
                view.shape()
            )));
        }
        // Release the GIL for the compute loop (P2-D3 / G15): the closure captures only a
        // `Copy` snapshot of the grid (plain f64/i64 data, read-only arithmetic) and a raw
        // ndarray view of the caller's buffer — no Python objects, no shared mutable state,
        // so concurrent calls from multiple threads are data-race free. Errors are impossible
        // inside the loop (`locate_in_grid` is infallible); the shape error above is raised
        // before releasing. The output array is built after re-acquiring the GIL.
        let grid: UniformDegreeGridSystem = self.0;
        let ids: Vec<i64> = py.allow_threads(|| {
            view.rows()
                .into_iter()
                .map(|row| grid.locate_in_grid(row[0], row[1]))
                .collect()
        });
        Ok(PyArray1::from_vec(py, ids))
    }

    /// Check whether a grid coordinate lies inside the grid
    ///
    /// Parameters
    /// ----------
    /// grid_coord: GridCoord
    ///     grid coordinate
    ///
    /// Returns
    /// ----------
    /// bool
    ///     ``0 <= grid_x < num_x_grids and 0 <= grid_y < num_y_grids``
    pub fn in_boundary_by_grid_coordinate(&self, grid_coord: &GridCoord) -> bool {
        self.0.in_boundary_by_grid_coordinate(grid_coord)
    }

    /// Convert a grid symbol into a grid coordinate
    ///
    /// Parameters
    /// ----------
    /// grid_symbol: str
    ///     grid symbol, format ``"G_{grid_x}_{grid_y}"``
    ///
    /// Returns
    /// ----------
    /// GridCoord
    ///     grid coordinate
    ///
    /// Raises
    /// ----------
    /// ValueError
    ///     if the symbol is malformed or outside the grid
    pub fn to_grid_coordinate(&self, grid_symbol: &str) -> PyResult<GridCoord> {
        Ok(self.0.grid_symbol_to_grid_coord(grid_symbol)?)
    }

    /// Convert a grid coordinate into the centroid coordinate of that cell
    ///
    /// Parameters
    /// ----------
    /// grid_coord: GridCoord
    ///     grid coordinate
    ///
    /// Returns
    /// ----------
    /// Coordinate
    ///     WGS84 centroid (cell width is ``span / num``)
    pub fn grid_coord_to_centroid_point(&self, grid_coord: &GridCoord) -> Coordinate {
        self.0.grid_coord_to_centroid_point(grid_coord)
    }

    /// Convert one grid symbol into the centroid coordinate of that cell
    ///
    /// Parameters
    /// ----------
    /// grid_symbol: str
    ///     grid symbol, format ``"G_{grid_x}_{grid_y}"``
    ///
    /// Returns
    /// ----------
    /// Coordinate
    ///     WGS84 centroid
    ///
    /// Raises
    /// ----------
    /// ValueError
    ///     if the symbol is malformed or outside the grid
    fn grid_symbol_to_centroid_coord(&self, grid_symbol: &str) -> PyResult<Coordinate> {
        let grid_coord = self.0.grid_symbol_to_grid_coord(grid_symbol)?;
        Ok(self.0.grid_coord_to_centroid_point(&grid_coord))
    }

    /// Convert a group of grid symbols into the centroid coordinates of their cells
    ///
    /// Parameters
    /// ----------
    /// grid_symbols: List[str]
    ///     grid symbols, each in the format ``"G_{grid_x}_{grid_y}"``
    ///
    /// Returns
    /// ----------
    /// List[Coordinate]
    ///     WGS84 centroids, in input order
    ///
    /// Raises
    /// ----------
    /// ValueError
    ///     if any symbol is malformed or outside the grid
    fn grid_symbols_to_centroid_coords(
        &self,
        grid_symbols: Vec<String>,
    ) -> PyResult<Vec<Coordinate>> {
        grid_symbols
            .iter()
            .map(|s| self.grid_symbol_to_centroid_coord(s))
            .collect()
    }

    /// Enumerate all cells as ``(grid_symbol, cell_id)``, row-major (``grid_y`` outer).
    ///
    /// Length equals ``len(self)``, ids are ``0..len(self)`` without gaps and match
    /// :meth:`locate_by_grid_coordinate`, so ``dict(grid.enumerate_grid_symbols())`` can feed a
    /// vocabulary directly.
    ///
    /// Returns
    /// ----------
    /// List[Tuple[str, int]]
    ///     ``(grid_symbol, cell_id)`` pairs
    pub fn enumerate_grid_symbols(&self) -> Vec<(String, i64)> {
        self.0.enumerate_grid_symbols()
    }

    fn __getstate__(&self) -> PyResult<Vec<u8>> {
        Ok(bincode::serialize(&self.0)
            .map_err(|e| TrajDLError::DataConvertionError(e.to_string()))?)
    }

    fn __setstate__(&mut self, state: Vec<u8>) -> PyResult<()> {
        self.0 = bincode::deserialize(&state)
            .map_err(|e| TrajDLError::DataConvertionError(e.to_string()))?;
        Ok(())
    }
}
