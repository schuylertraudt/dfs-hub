import json

import pytest

from ranker import settings
from ranker.config import load_priors
from ranker.normalize import probability_of_playing


def test_defaults_match_priors():
    p = load_priors()
    q = settings.apply(p, settings.defaults())
    assert q["autopick"]["target_percentile"] == p["autopick"]["target_percentile"] == 0.01
    assert q["autopick"]["correlated"] == p["autopick"]["correlated"]
    assert q["cv_scale"]["shrink"] == p["cv_scale"]["shrink"]
    assert q["cv_scale"]["clamp"] == list(p["cv_scale"]["clamp"])
    assert q["injury"]["use_api_probability"] is True


def test_apply_does_not_mutate():
    p = load_priors()
    q = settings.apply(p, {**settings.defaults(), "ceiling": "top50", "volatility": "full"})
    assert q["autopick"]["target_percentile"] == 0.5 and q["autopick"]["correlated"] is False
    assert q["cv_scale"]["shrink"] == 1.0 and q["cv_scale"]["clamp"] == [0.75, 1.5]
    assert p["autopick"]["target_percentile"] == 0.01 and p["cv_scale"]["shrink"] == 0.5


def test_validate_and_round_trip(tmp_path):
    assert settings.load(tmp_path) == settings.defaults()
    with pytest.raises(settings.SettingsError):
        settings.validate({"ceiling": "top2"})
    with pytest.raises(settings.SettingsError):
        settings.validate({"bogus": "x"})
    with pytest.raises(settings.SettingsError):
        settings.validate([1])
    assert settings.validate({"stacking": "on", "ceiling": "top5"}) == {**settings.defaults(), "ceiling": "top5"}
    s = settings.save(tmp_path, {"volatility": "off"})
    assert s == {**settings.defaults(), "volatility": "off"} == settings.load(tmp_path)
    (tmp_path / "settings.json").write_text("{bad")
    assert settings.load(tmp_path) == settings.defaults()


def test_injury_source():
    p = load_priors()
    assert probability_of_playing("Q", 0.19, "Q", p) == (0.19, "api")
    q = settings.apply(p, {**settings.defaults(), "injuries": "status"})
    assert probability_of_playing("Q", 0.19, "Q", q) == (pytest.approx(0.75), "default")
    assert probability_of_playing("O", 0.19, "O", q) == (0.0, "status")


def test_volatility_off_leaves_skill_players_at_one():
    import pandas as pd
    from ranker.sim import cv_scale
    p = settings.apply(load_priors(), {**settings.defaults(), "volatility": "off"})
    full = pd.DataFrame({"position": ["WR"] * 4, "ecr_rank": [1, 2, 3, 4], "ecr_std": [0.5, 3.0, 1.0, 1.0],
                         "ecr_imputed": [False] * 4})
    assert (cv_scale(full, p) == 1.0).all()
