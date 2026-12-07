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

"""Helper functions for the evaluation modules."""

import numpy as np


def compute_gt_indices_from_labels(
    query_labels: np.ndarray,
    db_labels: np.ndarray,
) -> np.ndarray:
    """Compute gt_indices from label arrays.

    Assumes each query label appears exactly once in the db. Label matching
    maps the GT of query[i] to its positional index in the db.

    Parameters
    ----------
    query_labels : (N,) array
        Label array of the queries (e.g. entity_id).
    db_labels : (M,) array
        Label array of the database.

    Returns
    -------
    gt_indices : (N,) int array
        gt_indices[i] = the positional index in the db matching query_labels[i].

    Raises
    ------
    ValueError
        If some query label cannot be matched in the db.
    """
    query_labels = np.asarray(query_labels)
    db_labels = np.asarray(db_labels)

    label_to_index = {label: idx for idx, label in enumerate(db_labels)}

    gt_indices = np.empty(len(query_labels), dtype=np.int64)
    for i, label in enumerate(query_labels):
        if label not in label_to_index:
            raise ValueError(
                f"Query label '{label}' at index {i} not found in db_labels."
            )
        gt_indices[i] = label_to_index[label]

    return gt_indices
