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

"""Evaluate T2VEC embeddings: mean rank of each query inside the database.

The mean-rank math itself is a library call since wave-6 batch-B (fifth
commit): ``trajdl.metrics.rank.mean_rank_t2vec`` registers this site's
per-db_size metric block verbatim.  The script keeps the evaluation
orchestration -- embedding loading, the sklearn L2 distance matrix (a
distance utility, not metric semantics: C14 ruling), the db-size loop
and the frozen stdout line that the golden extractor matches.
"""

import argparse
import os
from typing import Union

import numpy as np
from sklearn.metrics.pairwise import euclidean_distances
from trajdl.metrics.rank import mean_rank_t2vec

parser = argparse.ArgumentParser()
parser.add_argument("--folder", type=str, required=True)
parser.add_argument("--exp", choices=["exp1", "exp2", "exp3"])
parser.add_argument("--rate", nargs="*", type=float)
args = parser.parse_args()

folder = args.folder
exp_prefix = args.exp

rate_list = args.rate
if rate_list is None:
    rate_list = [None]


def load_vec(exp_prefix: str, type_: str, rate: Union[int, float]):
    vec = np.load(os.path.join(folder, "eval", f"{exp_prefix}-{type_}-{rate}-vec.npy"))
    labels = np.load(
        os.path.join(folder, "eval", f"{exp_prefix}-{type_}-{rate}-label.npy")
    )
    return vec, labels


for rate in rate_list:
    vec_in_query, labels_in_query = load_vec(exp_prefix, "query", rate)
    vec_in_db, labels_in_db = load_vec(exp_prefix, "db", rate)

    db_sizes = range(20000, 110000, 20000) if exp_prefix == "exp1" else [100000]
    for db_size in db_sizes:
        # shape is (num_query, num_db)，算距离
        # 距离矩阵是编排面输入（sklearn L2 距离工具，非指标语义，按设计留在
        # 脚本（编排面/指标语义分界）；rank 计数核自 wave-6 batch-B 第五提交起在库里
        dis = euclidean_distances(vec_in_query, vec_in_db[:db_size])

        # 指标语义（标签配对、完备性 assert、严格大于计数、均值）全部走库
        # （verbatim 注册，见 trajdl.metrics.rank.mean_rank_t2vec）
        mean_rank = mean_rank_t2vec(dis, labels_in_query, labels_in_db[:db_size])

        print(
            f"exp: {exp_prefix}, rate: {rate}, mean_rank: {mean_rank} with dbsize: {db_size}"
        )
