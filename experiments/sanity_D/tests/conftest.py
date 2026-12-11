"""Put experiments/sanity_D on sys.path so every test of this feature imports `sanity_d`."""

import sys
from pathlib import Path

_SANITY_D = Path(__file__).resolve().parents[1]
if str(_SANITY_D) not in sys.path:
    sys.path.insert(0, str(_SANITY_D))
