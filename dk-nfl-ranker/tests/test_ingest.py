import copy
import gzip
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from ranker.config import load_priors
from ranker.ingest import load_snapshot, resolve_week
from ranker.normalize import IngestError, build_player_table, probability_of_playing
from ranker.tiers import tiers_for_position

FIX = Path(__file__).parent / "fixtures" / "fp_2026_w14.json.gz"
PRIORS = load_priors()


@pytest.fixture(scope="module")
def fx():
    return json.loads(gzip.decompress(FIX.read_bytes()))


@pytest.fixture(scope="module")
def built(fx):
    return build_player_table(copy.deepcopy(fx["bodies"]), 2026, 14, PRIORS)


def bodies(fx):
    return copy.deepcopy(fx["bodies"])


# ---- validation: API returns 200 with wrong data on bad params -------------

def test_projection_position_fallback_rejected(fx):
    b = bodies(fx)
    b["projections"]["positions"] = "RB"  # what the API sends for position=FLEX
    with pytest.raises(IngestError, match="positions echo"):
        build_player_table(b, 2026, 14, PRIORS)


def test_wrong_week_rejected(fx):
    with pytest.raises(IngestError, match="season/week"):
        build_player_table(bodies(fx), 2026, 13, PRIORS)


def test_draft_ecr_rejected(fx):
    b = bodies(fx)
    b["ecr_QB"]["ranking_type_name"] = "draft"
    with pytest.raises(IngestError, match="ranking type"):
        build_player_table(b, 2026, 14, PRIORS)


def test_empty_ecr_rejected(fx):
    b = bodies(fx)
    b["ecr_TE"]["players"] = []
    with pytest.raises(IngestError, match="no rows"):
        build_player_table(b, 2026, 14, PRIORS)


# ---- table shape -----------------------------------------------------------

def test_table_keyed_on_fp_id(built):
    df, _ = built
    assert df.index.name == "fp_id"
    assert df.index.is_unique
    assert set(df["position"]) == {"QB", "RB", "WR", "TE", "K", "DST"}


def test_every_player_has_game(built):
    df, meta = built
    assert df["opp"].notna().all()
    assert (df["team"] != "FA").all()
    games = {g["team"]: g["opp"] for g in meta["games"]}
    assert all(games[games[t]] == t for t in games)  # symmetric pairings
    assert not [w for w in meta["warnings"] if w.startswith("games:")]


def test_ecr_without_projection_dropped(fx, built):
    df, meta = built
    proj_ids = {p["fpid"] for p in fx["bodies"]["projections"]["players"]}
    assert set(df.index) <= proj_ids
    assert meta["counts"]["dropped_ecr_without_projection"] > 0


def test_imputed_ranks_follow_ranked_and_clear_floor(built):
    df, _ = built
    for pos, g in df.groupby("position"):
        ranked, imp = g[~g["ecr_imputed"]], g[g["ecr_imputed"]]
        if len(imp):
            assert imp["ecr_rank"].min() == ranked["ecr_rank"].max() + 1
            floor = max(PRIORS["pool"]["no_ecr_abs_floor"], ranked["fp_pts_ppr"].min())
            assert (imp["fp_pts_ppr"] >= floor).all()
            # imputed order is by projection
            s = imp.sort_values("ecr_rank")["fp_pts_ppr"].to_numpy()
            assert (np.diff(s) <= 0).all()
        assert g["ecr_rank"].is_unique


def test_stats_numeric_and_named(built):
    df, meta = built
    for c in ("pass_yds", "pass_td", "rush_yds", "rec", "rec_yds", "fumbles", "two_pt", "fg", "dst_sack", "dst_pa"):
        assert df[c].dtype.kind == "f"
        assert df[c].notna().all()
    assert not [w for w in meta["warnings"] if "unknown stat" in w]
    allen = df[df["name"] == "Josh Allen"].iloc[0]
    assert allen["pass_yds"] > 150 and allen["home"] in (True, False)


# ---- injuries --------------------------------------------------------------

def test_hard_status_overrides_api_probability():
    # Week-13 report: OUT players carried stale probability_of_playing up to 1.0
    assert probability_of_playing("O", 1.0, "OUT", PRIORS) == (0.0, "status")
    assert probability_of_playing("IR", 0.6, "IR", PRIORS) == (0.0, "status")
    p, src = probability_of_playing("D", 0.9, "Doubtful", PRIORS)
    assert src == "status" and p == pytest.approx(0.25)


def test_soft_status_uses_api_then_default():
    assert probability_of_playing("Q", 0.81908, "Questionable", PRIORS) == (0.81908, "api")
    assert probability_of_playing("Q", np.nan, "Questionable", PRIORS) == (pytest.approx(0.75), "default")
    assert probability_of_playing(None, np.nan, None, PRIORS) == (pytest.approx(0.98), "default")
    # unmapped designation treated as Q
    assert probability_of_playing(None, np.nan, "Day-to-day", PRIORS)[0] == pytest.approx(0.75)


def test_injuries_applied_in_table(built):
    df, _ = built
    addison = df[df["name"] == "Jordan Addison"].iloc[0]
    assert addison["injury_status"] == "Q" and addison["p_play"] == pytest.approx(0.81908)
    adams = df[df["name"] == "Davante Adams"].iloc[0]  # IR but still projected 13.3
    assert adams["injury_status"] == "IR" and adams["p_play"] == 0.0
    healthy = df[df["injury_status"].isna()]
    assert np.allclose(healthy["p_play"], 0.98)


# ---- tiers -----------------------------------------------------------------

def test_tier_rule():
    avg = np.array([1.0, 1.4, 2.0, 2.6, 6.0, 6.5])
    std = np.array([0.0, 0.5, 1.0, 1.0, 2.0, 2.0])
    # head 1.0 (std floored 0.5, k=1.5 -> 0.75): 1.4 joins, 2.0 starts tier 2 (width 1.5): 2.6 joins; 6.0 new
    assert tiers_for_position(avg, std, 1.5, 0.5).tolist() == [1, 1, 2, 2, 3, 3]


def test_tiers_monotone_in_rank(built):
    df, _ = built
    for _, g in df.groupby("position"):
        t = g.sort_values("ecr_rank")["ecr_tier"].to_numpy()
        assert t[0] == 1 and (np.diff(t) >= 0).all()


# ---- snapshot IO + week resolution -----------------------------------------

def test_snapshot_round_trip(fx, tmp_path):
    for tag, body in fx["bodies"].items():
        (tmp_path / f"{tag}.json").write_text(json.dumps({"body": body}))
    (tmp_path / "manifest.json").write_text(json.dumps(fx["manifest"]))
    b, m = load_snapshot(tmp_path)
    assert set(b) == set(fx["bodies"]) and m["week"] == 14
    df, _ = build_player_table(b, m["season"], m["week"], PRIORS)
    assert len(df) > 300


class _Resp:
    def __init__(self, data):
        self.data, self.ok, self.error = data, True, None


class _Client:
    def __init__(self, week, kicks):
        self.body = {"week": str(week), "players": [{"player_game_kickoff_ts": k} for k in kicks]}

    def get(self, *a, **k):
        return _Resp(self.body)


def test_resolve_week_rolls_after_last_kickoff():
    now = datetime(2026, 12, 8, 3, 0, tzinfo=timezone.utc)
    past, future = int(now.timestamp()) - 3600, int(now.timestamp()) + 3600
    assert resolve_week(_Client(13, [past - 99, past]), 2026, now)[0] == 14
    assert resolve_week(_Client(13, [past, future]), 2026, now)[0] == 13
