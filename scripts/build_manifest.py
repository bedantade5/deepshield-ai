"""Build standardized VCapAV metadata manifest from remote HF archives or local files."""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from deepshield.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(["build-manifest", *sys.argv[1:]]))
