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

"""Logging configuration for the TrajDL package.

Cloud batch-job containers only capture a process' stdout, so progress and
information lines that used to be bare ``print`` calls are emitted through
the ``trajdl`` logger.  ``configure`` (invoked once by ``import trajdl``)
attaches a message-only ``StreamHandler`` to that logger, keeping the log
output byte-identical to the prints it replaced.

Design notes:

- ``propagate`` is deliberately left untouched (``True``).  A host
  application that configures its own root handler may therefore see a line
  twice; silencing that is the host's call, and turning propagation off would
  hide the records from ``pytest``'s ``caplog``.
- ``configure`` is idempotent: the stdout handler is attached only when the
  named logger has no handler of its own, and existing handlers are never
  removed or replaced.
- The channel covers every record, warnings included: the package's
  pre-existing ``logger.warning`` calls also travel this logger to the stdout
  handler, whereas they used to fall through to ``logging.lastResort``
  (stderr).  A host application that wants warnings on stderr should attach
  its own handler, and should expect a duplicate warning if it also configures
  the root logger.
"""

import logging
import sys
from typing import Optional, TextIO

DEFAULT_LOGGER_NAME = "trajdl"

# Message-only formatting: the converted lines must stay byte-identical to the
# bare prints they replace (no level prefix, no logger name, no newline change).
MESSAGE_FORMAT = "%(message)s"


def configure(
    level: int = logging.INFO,
    stream: Optional[TextIO] = None,
    logger_name: str = DEFAULT_LOGGER_NAME,
) -> None:
    """Attach a stdout handler to ``logger_name`` and set its level.

    Parameters
    ----------
    level : int, optional
        The level set on ``logger_name``. Default is ``logging.INFO``.
    stream : TextIO, optional
        The stream of the attached handler. Default is ``sys.stdout`` (the
        only channel cloud batch-job containers capture).
    logger_name : str, optional
        The logger to configure. Default is ``"trajdl"``.

    Notes
    -----
    Idempotent: the handler is attached only when the logger has none, and no
    existing handler is removed. ``propagate`` is left at its default value so
    root-level handlers (e.g. ``caplog``) still receive the records.
    """
    logger = logging.getLogger(logger_name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout if stream is None else stream)
        handler.setFormatter(logging.Formatter(MESSAGE_FORMAT))
        logger.addHandler(handler)
    logger.setLevel(level)
