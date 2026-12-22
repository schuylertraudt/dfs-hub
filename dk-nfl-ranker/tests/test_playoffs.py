import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ranker import bracket, futures, playoffs
from ranker.autopick import Engine, FieldModel, boards_for, draw_pods
from ranker.contest import load_contest

FIX = Path(__file__).parent / "fixtures" / "futures_2026w16.json"
PBB = load_contest("dk_playoff_best_ball")


@pytest.fixture(scope="module")
def teams():
    return futures.teams(json.loads(FIX.read_text())["body"])


def test_futures_consistent(teams):
    assert len(teams) == 32
    for _, g in teams.groupby("conference"):
        assert g["p_make"].sum() == pytest.approx(7.0, abs=1e-6)
        assert g["p_div"].sum() == pytest.approx(4.0, abs=1e-6)
        assert g["p_conf"].sum() == pytest.approx(1.0, abs=1e-6)
    for _, g in teams.groupby("division"):
        assert g["p_div"].sum() == pytest.approx(1.0, abs=1e-6)
    assert teams["p_sb"].sum() == pytest.approx(1.0, abs=1e-6)
    assert (teams["p_make"] + 1e-9 >= teams[["p_div", "p_conf"]].max(axis=1)).all()
    assert (teams["p_make"] <= 1 + 1e-9).all()
    # no Super Bowl / conference price -> out, even with a stray make-playoffs price (NO)
    assert teams.loc["NO", "p_make"] == 0 and teams.loc["MIA", "p_make"] == 0
    # priced to win the conference, no make-playoffs price -> clinched
    assert teams.loc["SF", "p_make"] == 1.0
    # NFC West has no division prices: the team with the most projected wins takes it
    assert teams.loc["SF", "p_div"] == 1.0 and teams.loc["SEA", "p_div"] == 0.0


def test_bracket_structure_and_fit(teams):
    b, meta = bracket.build(teams, {}, 4000, 3)
    S = 4000
    # 6 Wild Card games, 4 Divisional, 2 Conference, 1 Super Bowl in every sim
    assert (b.plays.sum(2) == np.array([12, 8, 4, 2])[:, None]).all()
    for cf in ("AFC", "NFC"):
        idx = np.nonzero((teams["conference"] == cf).to_numpy())[0]
        sd = b.seed[:, idx]
        for k in range(1, 8):
            assert ((sd == k).sum(1) == 1).all()
    # seed 1 has the bye: never plays the Wild Card round
    assert not (b.plays[0] & (b.seed == 1)).any()
    # every Divisional team played the Wild Card round or had the bye
    assert not (b.plays[1] & ~b.plays[0] & (b.seed != 1)).any()
    assert meta["max_abs_error_p_conf"] < 0.01
    sim = bracket.summary(b, teams)
    assert np.abs(sim["sim_make"] - teams["p_make"]).max() < 0.03
    assert np.abs(sim["sim_champ"] - teams["p_sb"]).max() < 0.05
    assert sim.loc["NO", "exp_games"] == 0


def test_seed_override(teams):
    fixed = {"BUF": 1, "DEN": 2, "JAC": 3, "CIN": 4, "KC": 5, "PIT": 6, "CLE": 7,
             "SF": 1, "CHI": 2, "CAR": 3, "NYG": 4, "MIN": 5, "DET": 6, "SEA": 7}
    b, meta = bracket.build(teams, {}, 2000, 1, fixed)
    i = {t: k for k, t in enumerate(b.teams)}
    assert not b.plays[0][:, i["BUF"]].any() and b.plays[0][:, i["KC"]].all()
    assert (b.seed[:, i["SEA"]] == 7).all() and (b.seed[:, i["LAR"]] == 0).all()


def test_tournament_math():
    t = playoffs.Tournament("x", "x", 10.0, [6, 6, 6, 100], [1, 1, 1], {3: [(1, 1, 1000.0), (2, 10, 100.0)],
                                                                        2: [(1, 1, 5.0)]})
    assert t.entries == 100 * 216
    # 600 entries reach round 3: 100 contests pay 5 each; the final pays 1000 + 9 x 100
    assert t.prize_pool == pytest.approx(100 * 5 + 1900)


def test_tournaments_config():
    tours = playoffs.load_tournaments(PBB)
    assert tours[0].id == "millionaire" and len(tours) >= 2
    for t in tours:
        assert len(t.sizes) == 4 and len(t.advance) == 3
        assert 0 < t.prize_pool / (t.entries * t.entry_fee) < 1.0


def _synthetic(seed=0, N=90, S=600):
    rng = np.random.default_rng(seed)
    pos = np.array(["QB"] * 12 + ["RB"] * 24 + ["WR"] * 34 + ["TE"] * 20)
    team = np.array([f"T{k % 8}" for k in range(N)])
    pool = pd.DataFrame({"position": pos, "team": team, "p_play": 1.0, "ecr_rank": np.arange(N) + 1.0},
                        index=np.arange(1000, 1000 + N))
    mu = rng.uniform(4, 18, N)
    RP = (rng.gamma(4.0, 1.0, (4, S, N)) * mu / 4).astype(np.float32)
    RP[0][:, :20] = 0                                  # a "bye" for the first 20 players in round 1
    return pool, RP, mu


def test_objective_field_rates_and_order():
    pool, RP, mu = _synthetic()
    t = playoffs.Tournament("x", "x", 10.0, [6, 6, 6, 30], [1, 1, 1], {3: [(1, 1, 1000.0), (2, 5, 100.0)]})
    obj = playoffs.TournamentObjective(RP, pool["position"].to_numpy(), PBB, t,
                                       {"score_grid_max": 320, "score_smooth": 1.5, "tail_quantile": 0.98})
    eng = Engine(pool, PBB)
    adp = np.argsort(np.argsort(-mu)) + 1.0
    f = FieldModel("adp", adp, 2.0, 0.25, 1.0)
    pods = draw_pods(eng, [f], PBB, 120, np.random.default_rng(1))
    obj.fit([f], pods)
    # survivors: 1, 1/6, 1/36, 1/216 of the field reach each round
    assert obj.field_rates[1] == pytest.approx(1 / 6, rel=0.05)
    assert obj.field_rates[2] == pytest.approx(1 / 36, rel=0.1)
    assert obj.field_rates[3] == pytest.approx(1 / 216, rel=0.2)
    sims = np.arange(RP.shape[1])
    ros = pods["adp"][(pods["adp"] >= 0).sum(1) == 12][:200]
    rep = obj.report(ros, sims)
    assert rep["p_reach_div"] == pytest.approx(1 / 6, rel=0.1)
    # a roster of the best players by mean beats a roster of the worst
    order = np.argsort(-mu)
    posn = pool["position"].to_numpy()

    def pick(idx):
        need = {"QB": 2, "RB": 3, "WR": 5, "TE": 2}
        out = []
        for i in idx:
            if need[posn[i]] > 0:
                out.append(i)
                need[posn[i]] -= 1
        return np.array([out])
    good, bad = pick(order), pick(order[::-1])
    assert obj.sim_values(good, sims).mean() > obj.sim_values(bad, sims).mean()
    assert obj.report(good, sims)["p_reach_div"] > 1 / 6


def test_engine_stacking_raises_team_concentration():
    pool, RP, mu = _synthetic(N=90)
    eng = Engine(pool, PBB)
    adp = np.argsort(np.argsort(-mu)) + 1.0
    team = pool["team"].to_numpy()

    def max_team(stack):
        rng = np.random.default_rng(5)
        out = []
        for _ in range(60):
            ros = eng.run(boards_for(adp, 2.0, 0.25, 6, rng), record=False, stack=stack)[0]
            for r in ros:
                out.append(pd.Series(team[r[r >= 0]]).value_counts().max())
        return np.mean(out)
    assert max_team(12.0) > max_team(0.0) + 0.5


def test_round_points_zero_without_a_game(teams):
    b, _ = bracket.build(teams, {}, 500, 2)
    pool = pd.DataFrame({"team": ["SF", "BUF", "KC", "NO"], "position": ["QB", "WR", "RB", "WR"],
                         "mean_base": [20.0, 15.0, 14.0, 12.0], "cv": [0.4, 0.6, 0.55, 0.6], "p_out": 0.0,
                         "pass_yds": [250.0, 0, 0, 0], "rec_yds": [0, 70.0, 20.0, 60.0], "rush_yds": [10.0, 0, 60.0, 0]},
                        index=[1, 2, 3, 4])
    from ranker.config import load_priors
    from ranker.contest import load_scoring
    RP = playoffs.round_points(pool, b, load_scoring("dk_nfl"), load_priors(), {}, 7)
    i = {t: k for k, t in enumerate(b.teams)}
    for r in range(4):
        for j, t in enumerate(pool["team"]):
            off = ~b.plays[r][:, i[t]]
            assert (RP[r][off, j] == 0).all()
    assert (RP[:, :, 3] == 0).all()                   # NO is out
    on = b.plays[0][:, i["KC"]]
    assert RP[0][on, 2].mean() > 5


def test_prize_cap_only_changes_the_optimized_value():
    pool, RP, mu = _synthetic(S=300)
    t = playoffs.Tournament("x", "x", 10.0, [6, 6, 6, 200], [1, 1, 1],
                            {3: [(1, 1, 100000.0), (2, 2, 5000.0), (3, 20, 100.0)]})
    assert t.prize_at(1) == 100000.0 and t.prize_at(2) == 5000.0 and t.prize_at(21) == 0.0
    cfg = {"score_grid_max": 320, "tail_quantile": 0.98}
    full = playoffs.TournamentObjective(RP, pool["position"].to_numpy(), PBB, t, {**cfg, "prize_cap_frac": 0})
    capd = playoffs.TournamentObjective(RP, pool["position"].to_numpy(), PBB, t, {**cfg, "prize_cap_frac": 0.01})
    assert full.cap is None and capd.cap == 5000.0          # top 1% of 200 = 2nd place
    eng = Engine(pool, PBB)
    f = FieldModel("adp", np.argsort(np.argsort(-mu)) + 1.0, 2.0, 0.25, 1.0)
    pods = draw_pods(eng, [f], PBB, 60, np.random.default_rng(2))
    full.fit([f], pods)
    capd.F, capd.n_fields = full.F, full.n_fields
    sims = np.arange(RP.shape[1])
    ros = pods["adp"][(pods["adp"] >= 0).sum(1) == 12][:50]
    a, b = full.report(ros, sims), capd.report(ros, sims)
    assert a["expected_return"] == b["expected_return"]
    assert b["expected_return_capped"] < b["expected_return"]
    assert capd.sim_values(ros, sims).mean() == pytest.approx(b["expected_return_capped"], abs=1e-4)


def test_build_main_hands_its_ingest_to_playoffs(monkeypatch):
    from ranker import build
    seen = {}

    def fake_run(*a, keep=None, **k):
        keep["ingested"] = ("full", {"season": 2026}, "snap")
        return []
    monkeypatch.setattr(build, "run", fake_run)
    monkeypatch.setattr(playoffs, "run", lambda **k: seen.update(k))
    assert build.main([]) == 0
    assert seen["ingested"][1] == {"season": 2026}
    seen.clear()
    assert build.main(["--no-playoffs"]) == 0 and not seen
    monkeypatch.setattr(playoffs, "run", lambda **k: (_ for _ in ()).throw(RuntimeError("boom")))
    assert build.main([]) == 0                              # BR is published; a playoff failure isn't fatal


def test_power_devig_takes_margin_from_long_shots():
    q = np.array([0.50, 0.30, 0.20, 0.10])            # overround 1.10
    p = futures.power_devig(q)
    assert p.sum() == pytest.approx(1.0)
    prop = q / q.sum()
    assert p[0] > prop[0] and p[-1] < prop[-1]       # favourite up, long shot down
    assert futures.power_devig([0.6, 0.4]).sum() == pytest.approx(1.0)   # fair already: unchanged
    assert futures.power_devig([0.6, 0.4])[0] == pytest.approx(0.6)


def test_demote_and_cv_factor():
    from ranker.autopick import demote
    L = np.array([3, 0, 4, 1, 2])
    dead = np.array([True, False, False, True, False])
    assert demote(L, dead).tolist() == [4, 1, 2, 3, 0]     # rows 0 and 3 last, order otherwise kept
    pc = {"cv_mean_exponent": 0.3, "cv_ref": {"WR": 15}, "cv_mean_clamp": [0.85, 1.6]}
    f = playoffs.cv_mean_factor(np.array(["WR", "WR", "WR", "K"]), np.array([15.0, 7.0, 40.0, 8.0]), pc)
    assert f[0] == pytest.approx(1.0) and f[1] > 1.2 and f[2] == pytest.approx(0.85) and f[3] == 1.0


def test_base_cache_fallback_only_for_byes_and_injuries(tmp_path):
    cols = dict(position="QB", fp_pts_ppr=0.0, injury_status=None, injury_type=None)
    old = pd.DataFrame([
        dict(cols, team="JAC", fp_pts_ppr=18.0),        # 1 benched starter: team plays, healthy, projected 0
        dict(cols, team="JAC", fp_pts_ppr=17.0),        # 2 injured: designation set
        dict(cols, team="SF", fp_pts_ppr=19.0),         # 3 team has no game this week
        dict(cols, team="JAC", fp_pts_ppr=20.0),        # 5 out this week, dropped by the ingest, OUT in the feed
    ], index=[1, 2, 3, 5])
    playoffs.base_cache(tmp_path, old, 2026, 14, 4)
    full = pd.DataFrame([
        dict(cols, team="JAC"),
        dict(cols, team="JAC", injury_status="O"),
        dict(cols, team="JAC", fp_pts_ppr=16.0),        # 4 the new starter
    ], index=[1, 2, 4])
    rows = playoffs.base_cache(tmp_path, full, 2026, 15, 4, write=False,
                               injuries={"2": ["O", "Ankle"], "5": ["O", "Concussion"]})
    pts = rows["fp_pts_ppr"]
    assert pts.get(1, 0) == 0                            # not revived
    assert pts[2] == 17.0 and rows.loc[2, "injury_status"] == "O"
    assert pts[3] == 19.0 and pts[4] == 16.0
    assert pts[5] == 20.0 and rows.loc[5, "injury_status"] == "O" and rows.loc[5, "injury_type"] == "Concussion"
    assert rows.loc[3, "injury_status"] is None or pd.isna(rows.loc[3, "injury_status"])


def test_model_fingerprint_blocks_reuse(tmp_path):
    from ranker.config import load_priors
    pri = load_priors()
    fp = playoffs.model_fp(pri)
    st = {"volatility": "half"}
    meta = {"settings": {"tournament": {"value": "millionaire"}, "volatility": {"value": "half"}}, "model_fp": fp}
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    assert playoffs.same_settings(tmp_path, "millionaire", st, fp)
    pri2 = json.loads(json.dumps(pri, default=str))
    pri2["playoffs"]["sb_tilt"] = 2.0
    assert not playoffs.same_settings(tmp_path, "millionaire", st, playoffs.model_fp(pri2))


def test_one_qb_per_team(teams):
    br, _ = bracket.build(teams, {}, 400, 3)
    t = br.teams[int(np.argmax(br.plays.sum((0, 1))))]
    pool = pd.DataFrame({"team": [t, t, t], "position": ["QB", "QB", "WR"], "mean_base": [18.0, 13.0, 12.0],
                         "cv": [0.4, 0.4, 0.6], "p_out": [0.5, 0.0, 0.0]}, index=[1, 2, 3])
    from ranker.config import load_priors
    pri = load_priors()
    RP = playoffs.round_points(pool, br, {}, pri, {}, 5)
    played = br.plays[:, :, list(br.teams).index(t)]
    a, b = RP[:, :, 0] > 0, RP[:, :, 1] > 0
    assert not (a & b).any()                                 # never both
    frac = (b.sum() / max(played.sum(), 1))
    assert 0.35 < frac < 0.6                                 # the backup plays about when the starter is out


def _mid_game_pull(offers, losing, dropped):
    """What books served on Dec 21 at 22:05 UTC: no make-playoffs price for some losing teams,
    and no prices at all for teams in live games."""
    ids = lambda o: {p.get("id") for p in o.get("participants", [])}
    out = []
    for o in offers:
        if o.get("market_id") == 121 and ids(o) & set(losing + dropped):
            continue
        if o.get("market_id") in (118, 119, 120):
            o = dict(o, selections=[s for s in o.get("selections", []) if s.get("participant") not in dropped])
        out.append(o)
    return out


def test_futures_mid_game_pull_rejected(tmp_path, teams):
    good = json.loads(FIX.read_text())["body"]
    assert futures.check(good) == []
    t = teams
    nfc = t[t["conference"] == "NFC"]
    losing = list(nfc.index[(nfc["W"] < nfc["L"]) & (nfc["p_conf"] > 0)][:5])
    dropped = list(nfc.sort_values("p_sb").index[-3:-1])       # two priced contenders vanish
    bad = _mid_game_pull(good, losing, dropped)
    bt = futures.teams(bad)
    assert not (bt.loc[losing, "source"] == "clinched (no make-playoffs price)").any()   # losing: not clinched
    assert futures.check(bad, good)                                                     # contenders gone
    # the server's case: the bad pull is newest on disk; it is skipped for the last good one
    d = tmp_path / "futures"; d.mkdir()
    (d / "a.json").write_text(json.dumps({"fetched_utc": "2026-12-20T12:00:00+00:00", "body": good}))
    (d / "b.json").write_text(json.dumps({"fetched_utc": "2026-12-21T22:05:00+00:00", "body": bad,
                                          "rejected": ["x"]}))
    assert futures.latest(d)[0].name == "a.json"
    # saved before this check existed (not marked): still skipped, compared with the pull before it
    (d / "b.json").write_text(json.dumps({"fetched_utc": "2026-12-21T22:05:00+00:00", "body": bad}))
    assert futures.latest(d)[0].name == "a.json"
    # no fetch while games are under way
    assert futures.busy([{"kickoff_ts": 1000}], 1000 + 3600) and not futures.busy([{"kickoff_ts": 1000}], 1000 + 6 * 3600)


def test_stale_division_prices_replaced_by_standings(teams):
    # the Dec 22 03:13 UTC pull, NFC South, with 3 games left for everyone
    df = teams.copy()
    df["games_left"] = 3
    south = {"CAR": (8, 6, 0.211, 1.0), "TB": (5, 9, 0.359, 0.359), "NO": (4, 10, 0.254, 0.405), "ATL": (4, 10, 0.176, 0.176)}
    for t, (w, l, d, m) in south.items():
        df.loc[t, ["W", "L", "T", "p_div", "p_make", "p_conf", "p_sb"]] = [w, l, 0, d, m, 0.01, 0.002]
    df.loc[[i for i in df.index if i not in south], "W"] += 1
    df["source"] = ""
    futures.reconcile(df)
    assert df.loc["CAR", "p_div"] > 0.95
    assert df.loc["NO", "p_div"] == 0 and df.loc["ATL", "p_div"] == 0 and df.loc["TB", "p_div"] < 0.05
    assert df.loc["NO", "p_make"] == 0 and df.loc["NO", "p_sb"] == 0
    assert "standings" in df.loc["CAR", "source"]


def test_clean_pull_left_to_the_market(teams):
    assert not teams["source"].str.contains("standings").any()


def test_one_playoff_build_per_season(tmp_path):
    from ranker.export import update_index
    name = playoffs.playoff_dir_name(2026)
    assert "-w" not in name
    for d in ("2026-w15-dk_playoff_best_ball-playoffs", "2026-w16-dk_playoff_best_ball-playoffs", name,
              "2026-w16-dk_br-main"):
        (tmp_path / d).mkdir()
        update_index(tmp_path, {"dir": d, "lock_ts": 1})
    assert sorted(playoffs.drop_other_builds(tmp_path, name)) == ["2026-w15-dk_playoff_best_ball-playoffs",
                                                                  "2026-w16-dk_playoff_best_ball-playoffs"]
    assert sorted(s["dir"] for s in update_index(tmp_path)["slates"]) == sorted([name, "2026-w16-dk_br-main"])


def test_failed_playoff_build_marks_only_playoffs_stale(tmp_path):
    from ranker.export import mark_stale, update_index
    for d, k in (("p", "playoffs"), ("b", None)):
        (tmp_path / d).mkdir()
        (tmp_path / d / "meta.json").write_text("{}")
        update_index(tmp_path, {"dir": d, "lock_ts": 1, "kind": k})
    assert mark_stale(tmp_path, "x", kind="playoffs") == ["p"]
    assert json.loads((tmp_path / "p" / "meta.json").read_text())["stale"] is True
    assert "stale" not in json.loads((tmp_path / "b" / "meta.json").read_text())
