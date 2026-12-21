import os
import sys

# Vercel loads this file directly, so make the ``bobby`` package importable.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bobby.app import app  # noqa: E402

__all__ = ["app"]
