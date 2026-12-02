#!/usr/bin/env python3
"""Run the offline CC0 synthetic demo pipeline from a repository checkout."""

from pathlib import Path
import sys


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = str(REPOSITORY_ROOT / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from m1_voice_tts.demo import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
