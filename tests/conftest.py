"""Pytest configuration: make ``Source/`` importable as the top-level root."""

from pathlib import Path
import sys

SOURCE_DIR = Path(__file__).resolve().parent.parent / "Source"
if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))
