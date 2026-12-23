"""Root-level Streamlit Cloud entrypoint for CourseLens."""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = str(ROOT_DIR / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from courselens.ui.app import main  # noqa: E402

main()
