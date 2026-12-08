from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

PKG = Path(__file__).resolve().parent
ROOT = PKG.parent


@lru_cache(maxsize=None)
def _load(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_priors(path: Path | None = None) -> dict:
    return _load(str(path or PKG / "priors.yaml"))
