"""Shared pytest setup (owner: Hamit).

Puts the repository root on sys.path, so every test can write
`from src import ...` or `from app import ...` without its own sys.path line.
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
