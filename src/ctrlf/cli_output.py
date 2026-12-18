"""Console output for user-invoked commands."""

from __future__ import annotations

import sys
from typing import TextIO


def write_message(*values: object, file: TextIO | None = None) -> None:
    """Write a complete message to the selected console stream."""
    stream = file if file is not None else sys.stdout
    stream.write(" ".join(map(str, values)) + "\n")
