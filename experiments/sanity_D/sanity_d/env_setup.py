"""Environment every entry script needs before it imports anything from `services`.

Importing this module is enough. `services.inference` reads DATA_ROOT and NEURAL_LAM_PATH
at import time, and its defaults (`<repo>/data`, `<repo>/models/neural-lam`) do not exist.
`setdefault` so values the user exported win, as notebooks/figure3_builder.py does.
"""

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]

os.environ.setdefault("DATA_ROOT", str(REPO_ROOT / "backend" / "data"))
os.environ.setdefault("NEURAL_LAM_PATH", str(REPO_ROOT / "backend" / "neural-lam"))

for _p in (REPO_ROOT / "backend" / "src", REPO_ROOT / "scripts", REPO_ROOT / "backend" / "neural-lam"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
