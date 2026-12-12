"""Ranking settings the site can change (data/settings.json), applied to the priors at build time.

    ceiling     what the pre-rank optimizes for: finishing in the top X% of the field.
                top1 rewards ceiling most; top50 is close to plain projected points.
    volatility  how much expert disagreement (ECR spread) widens a RB/WR/TE's outcome range:
                off, half (default), full. QB volatility from rushing share is kept in all three.
    stacking    whether same-game correlation counts in the pre-rank (off by default; the live
                draft tab always counts it).
    injuries    fp: FantasyPros' play probability for questionable players (default);
                status: a fixed probability by designation (Q 0.75), ignoring FP's number.

Settings apply to every slate; a change takes effect at the next build.
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path

SCHEMA: dict[str, dict] = {
    "ceiling": {"default": "top1", "options": {
        "top1": "Top 1% (max ceiling)", "top5": "Top 5%", "top20": "Top 20%", "top50": "Top 50% (projection)"}},
    "volatility": {"default": "half", "options": {
        "off": "Off", "half": "Half (default)", "full": "Full"}},
    "stacking": {"default": "off", "options": {"off": "Off", "on": "On"}},
    "injuries": {"default": "fp", "options": {
        "fp": "FantasyPros play probability", "status": "By status only (Q = 75%)"}},
}
TARGET = {"top1": 0.01, "top5": 0.05, "top20": 0.20, "top50": 0.50}
VOLATILITY = {"off": (0.0, [0.85, 1.25]), "half": (0.5, [0.85, 1.25]), "full": (1.0, [0.75, 1.5])}
FILE = "settings.json"


class SettingsError(ValueError):
    pass


def defaults() -> dict:
    return {k: v["default"] for k, v in SCHEMA.items()}


def validate(raw) -> dict:
    if not isinstance(raw, dict):
        raise SettingsError("settings must be a JSON object")
    unknown = set(raw) - set(SCHEMA)
    if unknown:
        raise SettingsError(f"unknown setting(s): {', '.join(sorted(unknown))}")
    out = defaults()
    for k, v in raw.items():
        if v not in SCHEMA[k]["options"]:
            raise SettingsError(f"{k}: must be one of {', '.join(SCHEMA[k]['options'])}")
        out[k] = v
    return out


def load(data_dir: Path) -> dict:
    f = Path(data_dir) / FILE
    try:
        return validate(json.loads(f.read_text()))
    except (OSError, ValueError):
        return defaults()


def save(data_dir: Path, raw) -> dict:
    s = validate(raw)
    d = Path(data_dir)
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / (FILE + ".tmp")
    tmp.write_text(json.dumps(s, indent=1))
    os.replace(tmp, d / FILE)
    return s


def apply(priors: dict, s: dict) -> dict:
    """Copy of priors with the settings applied."""
    p = copy.deepcopy(priors)
    p["autopick"]["target_percentile"] = TARGET[s["ceiling"]]
    p["autopick"]["correlated"] = s["stacking"] == "on"
    shrink, clamp = VOLATILITY[s["volatility"]]
    p["cv_scale"]["shrink"] = shrink
    p["cv_scale"]["clamp"] = clamp          # shrink 0 leaves RB/WR/TE at 1; QBs keep rush-share scaling
    p["injury"]["use_api_probability"] = s["injuries"] == "fp"
    return p


def describe(s: dict) -> dict:
    return {k: {"value": s[k], "label": SCHEMA[k]["options"][s[k]]} for k in SCHEMA}
