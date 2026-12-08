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

import random

from trajdl import LocSeq, count_locations


def test_count_locations():
    candidates = ["A", "B", None]
    for _ in range(100):
        ground_truth = {c: random.randint(1, 100) for c in candidates}
        loc_seqs = []
        for c, count in ground_truth.items():
            loc_seqs.extend([c] * count)

        assert count_locations([loc_seqs]) == ground_truth
        assert count_locations([LocSeq.from_list(loc_seqs)]) == ground_truth
    # TODO: finish this test
