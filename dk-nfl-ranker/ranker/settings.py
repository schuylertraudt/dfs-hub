"""Ranking settings the site can switch between, as changes to the priors.

    ceiling     what the pre-rank optimizes for: finishing in the top X% of the field.
                top1 rewards ceiling most; top50 is close to plain projected points.
    volatility  how much expert disagreement (ECR spread) widens a RB/WR/TE's outcome range:
                off, half (default), full. QB volatility from rushing share is kept in all three.
    injuries    fp: FantasyPros' play probability for questionable players (default);
                status: a fixed probability by designation (Q 0.75), ignoring FP's number.

The build publishes the default combination; ranker.variants precomputes the others and the
site switches between them in the browser (no rebuild).

Playoff best ball has its own pair (playoff_schema): tournament (contests/dk_playoff_best_ball.yaml,
the list is optimized for its contest sizes and prizes) and volatility as above.
"""

from __future__ import annotations

import copy

SCHEMA: dict[str, dict] = {
    "ceiling": {"default": "top1", "options": {
        "top1": "Top 1% (max ceiling)", "top5": "Top 5%", "top20": "Top 20%", "top50": "Top 50% (projection)"}},
    "volatility": {"default": "half", "options": {
        "off": "Off", "half": "Half (default)", "full": "Full"}},
    "injuries": {"default": "fp", "options": {
        "fp": "FantasyPros play probability", "status": "By status only (Q = 75%)"}},
}
TARGET = {"top1": 0.01, "top5": 0.05, "top20": 0.20, "top50": 0.50}
VOLATILITY = {"off": (0.0, [0.85, 1.25]), "half": (0.5, [0.85, 1.25]), "full": (1.0, [0.75, 1.5])}


def defaults() -> dict:
    return {k: v["default"] for k, v in SCHEMA.items()}


def apply(priors: dict, s: dict) -> dict:
    """Copy of priors with the settings applied."""
    p = copy.deepcopy(priors)
    p["autopick"]["target_percentile"] = TARGET[s["ceiling"]]
    shrink, clamp = VOLATILITY[s["volatility"]]
    p["cv_scale"]["shrink"] = shrink
    p["cv_scale"]["clamp"] = clamp          # shrink 0 leaves RB/WR/TE at 1; QBs keep rush-share scaling
    p["injury"]["use_api_probability"] = s["injuries"] == "fp"
    return p


def describe(s: dict) -> dict:
    return {k: {"value": s[k], "label": SCHEMA[k]["options"][s[k]]} for k in SCHEMA}


def playoff_schema(tournaments) -> dict:
    """Settings of playoff best ball lists, in key order (tournament first)."""
    return {"tournament": {"default": tournaments[0].id, "label": "Tournament",
                           "options": {t.id: t.label for t in tournaments}},
            "volatility": {**SCHEMA["volatility"], "label": "Volatility (expert disagreement)"}}


def playoff_key(tournament: str, volatility: str) -> str:
    return f"{tournament}.{volatility}"
