# Copyright 2026 All authors of TrajDL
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

"""Tests for ``trajdl.logging_setup.configure``."""

import io
import logging

from trajdl.logging_setup import configure


def test_configure_is_idempotent_and_message_only():
    buf = io.StringIO()
    lg = logging.getLogger("trajdl_test_log")
    try:
        configure(logger_name="trajdl_test_log", stream=buf, level=logging.INFO)
        configure(logger_name="trajdl_test_log", stream=buf, level=logging.INFO)
        assert len(lg.handlers) == 1
        assert lg.propagate is True
        lg.info("plain line")
        assert buf.getvalue() == "plain line\n"
        lg.setLevel(logging.WARNING)
        lg.info("dropped")
        assert "dropped" not in buf.getvalue()
    finally:
        # Drop the handler the test attached so that re-running it in the same
        # process does not hit ``configure``'s attach-only-when-empty no-op.
        for handler in list(lg.handlers):
            lg.removeHandler(handler)
            handler.close()
