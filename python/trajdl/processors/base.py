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

"""Base class for trajectory feature processors.

A FeatureProcessor converts raw trajectories into model-ready inputs (dict).
Each algorithm implements its own FeatureProcessor subclass.

FeatureProcessor is a superset of Tokenizer:
- Simple algorithms (T2VEC): internally calls Tokenizer only
- Complex algorithms (TrajCL): calls Tokenizer + continuous feature construction
- Special algorithms (TrjSR): calls GridSystem + image rendering, no Tokenizer

FeatureProcessor also provides collate logic, because only it knows which fields
are produced, their shapes, and types. This is critical for inference/serving
scenarios where data bypasses the DataModule — FeatureProcessor + collate form
a complete "request preprocessor".
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List

import pyarrow as pa

from .. import Trajectory


class BaseFeatureProcessor(ABC):
    """Trajectory feature processor base class.

    Responsible for converting raw trajectories into model-acceptable inputs
    (as dicts). Each algorithm implements its own FeatureProcessor.

    The process() output keys correspond 1:1 to the Encoder.encode() parameters.
    """

    @abstractmethod
    def process(self, trajectory: Trajectory) -> Dict[str, Any]:
        """Convert a single raw trajectory into model input.

        Parameters
        ----------
        trajectory : Trajectory
            Raw trajectory object.

        Returns
        -------
        Dict[str, Any]
            Field names correspond to Encoder.encode() parameter names.
        """
        raise NotImplementedError

    @abstractmethod
    def collate(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Merge multiple process() outputs into a batched model input.

        Handles padding, tensor conversion, etc. Field names match those
        from process(), but values become batched tensors.

        Parameters
        ----------
        batch : List[Dict[str, Any]]
            Multiple process() outputs.

        Returns
        -------
        Dict[str, Any]
            Batched model input; can be passed as model.encode(**result).
        """
        raise NotImplementedError

    @abstractmethod
    def schema(self) -> pa.Schema:
        """Declare the Arrow schema for process() output.

        Must be manually configured by subclasses. Automatic inference is
        not viable because:
        - Arrow type precision (int32 vs int64) must be explicit
        - Nullable semantics require explicit declaration
        - Serialization strategy (e.g., image as large_binary) depends on
          business decisions

        Use cases:
        1. Determine column types when creating feature_table
        2. Validate existing feature_table against FeatureProcessor
        3. Verify schema compatibility when loading datasets

        Returns
        -------
        pa.Schema
            Arrow schema with field names matching process() output keys.
        """
        raise NotImplementedError

    def validate_schema(self, table: pa.Table) -> None:
        """Validate that a feature_table's schema matches the declaration.

        Parameters
        ----------
        table : pa.Table
            The feature table to validate.

        Raises
        ------
        ValueError
            If required columns are missing or have type mismatches.
        """
        expected = self.schema()
        actual = table.schema
        for field in expected:
            if field.name not in actual.names:
                raise ValueError(f"Missing column in feature_table: {field.name}")
            actual_field = actual.field(field.name)
            if actual_field.type != field.type:
                raise ValueError(
                    f"Type mismatch for '{field.name}': "
                    f"expected {field.type}, got {actual_field.type}"
                )

    def validate_output(self, output: Dict[str, Any]) -> None:
        """Debug helper: validate that a process() output has all required keys.

        Call once at the start of preprocessing to fail fast on schema issues.

        Parameters
        ----------
        output : Dict[str, Any]
            A single process() output.

        Raises
        ------
        ValueError
            If required keys are missing from the output.
        """
        expected = self.schema()
        for field in expected:
            if field.name not in output:
                raise ValueError(f"process() output missing key: {field.name}")

    def batch_process(self, trajectories: List[Trajectory]) -> Dict[str, Any]:
        """Convenience: batch process + collate in one step.

        Parameters
        ----------
        trajectories : List[Trajectory]
            Raw trajectories to process.

        Returns
        -------
        Dict[str, Any]
            Batched model input ready for model.encode(**result).
        """
        items = [self.process(traj) for traj in trajectories]
        return self.collate(items)
