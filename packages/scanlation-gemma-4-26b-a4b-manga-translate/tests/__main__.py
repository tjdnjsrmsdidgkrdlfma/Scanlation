"""Translator test suite: ``python -m tests`` (from this package's directory)."""
from __future__ import annotations

import sys

from scanlation_sdk.testing import run_modules
from tests import test_translator

if __name__ == "__main__":
    sys.exit(run_modules([test_translator]))
