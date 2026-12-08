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

"""trajdl.evaluation 上收（tasks.py + encoders 注册表）的单测——WS2 合流 Task 1。

保留两组断言：
1. 面存在：顶层 re-export 与 tasks 模块可导入且公开符号可调用；
2. 注册表语义：重复注册同名抛错（用独立子注册名，不污染全局 EMBEDDING_SOURCES）。

已退役断言组（随旧脚本副本删除自然退役，Task 2/3）：
- AST 等值门禁（tasks.py vs unite / transfertraj 两份旧副本）——旧副本是迁移
  期的一致性证据，副本删除后不再存在被比对对象；
- tasks 符号面 ⊇ 旧副本 ``dir()`` 公开面比对——同理依赖旧副本文件。
"""

import pytest
from trajdl.evaluation import (
    EMBEDDING_SOURCES,
    UniTEEncoderAdapter,
    register_embedding_source,
)
from trajdl.evaluation.tasks import (
    build_search_indices,
    build_task_samples,
    samples_to_embedding_batch,
)


class TestSurfaceExists:
    def test_top_level_reexports(self):
        assert callable(register_embedding_source)
        assert isinstance(EMBEDDING_SOURCES, dict)
        assert isinstance(UniTEEncoderAdapter, type)

    def test_tasks_module_symbols(self):
        assert callable(build_task_samples)
        assert callable(samples_to_embedding_batch)
        assert callable(build_search_indices)


class TestRegistrySemantics:
    def test_duplicate_registration_raises(self):
        """重复注册同名必须抛错（对照 adapter 契约测试 test_registry_contract 的注册契约风格）。

        用独立子注册名 + finally 清理，避免污染全局 EMBEDDING_SOURCES。
        """
        name = "uplift-test-dummy"

        class _DummyAdapter(UniTEEncoderAdapter):
            input_kind = "tokens"

            def encode(self, batch): ...

            @classmethod
            def from_args(cls, args): ...

        try:
            register_embedding_source(name)(_DummyAdapter)
            assert EMBEDDING_SOURCES[name] is _DummyAdapter
            assert _DummyAdapter.source_name == name
            with pytest.raises(ValueError):
                register_embedding_source(name)(_DummyAdapter)
        finally:
            EMBEDDING_SOURCES.pop(name, None)
