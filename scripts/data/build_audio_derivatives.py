#!/usr/bin/env python3
"""Run the T02 derivative builder from a repository checkout."""

from pathlib import Path
import sys


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from m1_voice_tts.data.derive import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
