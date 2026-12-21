"""Turn raw FantasyPros responses into one player table keyed on FP player ID.

Built from the shapes recorded in Phase 0 (docs/PHASE0_FINDINGS.md):
  projections : body.players[] {fpid, name, position_id, team_id, stats{...}}
  ecr_<POS>   : body.players[] {player_id, rank_ecr, rank_min, rank_max, rank_ave,
                rank_std, player_opponent, player_opponent_id, player_game_kickoff_ts, ...}
  injuries    : body.injuries[] {player_id, status, status_short, probability_of_playing, ...}
  players     : body.players[] {player_id, player_name, short_name, position_id, team_id, ...}
"""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .tiers import assign_tiers

POSITIONS = ["QB", "RB", "WR", "TE", "K", "DST"]

STAT_MAP = {
    "pass_att": "pass_att", "pass_cmp": "pass_cmp", "pass_yds": "pass_yds", "pass_tds": "pass_td",
    "pass_ints": "pass_int", "rush_att": "rush_att", "rush_yds": "rush_yds", "rush_tds": "rush_td",
    "rec_rec": "rec", "rec_yds": "rec_yds", "rec_tds": "rec_td", "fumbles": "fumbles",
    "2pt_tds": "two_pt", "ret_tds": "ret_td",
    "fg": "fg", "fga": "fga", "xpt": "xp",
    "def_sack": "dst_sack", "def_int": "dst_int", "def_fr": "dst_fr", "def_ff": "dst_ff",
    "def_td": "dst_td", "def_safety": "dst_safety", "def_pa": "dst_pa", "def_retd": "dst_ret_td",
    "def_tyda": "dst_yds_allowed",
}
STAT_COLUMNS = list(dict.fromkeys(STAT_MAP.values()))
# Present in the payload, deliberately unused: FP's own point totals (we re-score)
# and bonus flags (always 0 in Phase 0; bonuses come from simulated yardage).
STAT_IGNORED = {"points", "points_half", "pass_yds_300", "pass_yds_400", "rush_yds_100", "rush_yds_200",
                "rec_yds_100", "rec_yds_200", "scrimage_yards_100", "scrimage_yards_200"}


class IngestError(RuntimeError):
    pass


def _f(x) -> float:
    if x is None or x == "":
        return np.nan
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


# --------------------------------------------------------------------------- #
# validation: the API answers 200 with the wrong data on bad params
# --------------------------------------------------------------------------- #

def validate(bodies: dict, season: int, week: int) -> None:
    errs = []
    for tag in ["players", "projections", "injuries"] + [f"ecr_{p}" for p in POSITIONS]:
        if tag not in bodies or not isinstance(bodies[tag], dict):
            errs.append(f"{tag}: missing from snapshot")
    if errs:
        raise IngestError("; ".join(errs))

    pj = bodies["projections"]
    echo = set(str(pj.get("positions", "")).split(","))
    if echo != set(POSITIONS):
        errs.append(f"projections: positions echo {pj.get('positions')!r} != ALL "
                    "(the API silently falls back to RB on a bad position)")
    if str(pj.get("week")) != str(week) or str(pj.get("season")) != str(season):
        errs.append(f"projections: season/week echo {pj.get('season')}/{pj.get('week')} != {season}/{week}")
    if not pj.get("players"):
        errs.append("projections: no rows")
    for pos in POSITIONS:
        b = bodies[f"ecr_{pos}"]
        if b.get("position_id") != pos:
            errs.append(f"ecr_{pos}: position echo {b.get('position_id')!r}")
        if str(b.get("week")) != str(week) or str(b.get("year")) != str(season):
            errs.append(f"ecr_{pos}: season/week echo {b.get('year')}/{b.get('week')} != {season}/{week}")
        if b.get("ranking_type_name") != "weekly":
            errs.append(f"ecr_{pos}: ranking type {b.get('ranking_type_name')!r} != weekly")
        if b.get("scoring") != "PPR":
            errs.append(f"ecr_{pos}: scoring {b.get('scoring')!r} != PPR")
        if not b.get("players"):
            errs.append(f"ecr_{pos}: no rows (weekly ECR not published yet?)")
    if not isinstance(bodies["injuries"].get("injuries"), list):
        errs.append("injuries: no injuries[] list")
    if errs:
        raise IngestError("; ".join(errs))


# --------------------------------------------------------------------------- #
# per-endpoint frames
# --------------------------------------------------------------------------- #

def projections_frame(body: dict, warnings: list) -> pd.DataFrame:
    rows, unknown = [], set()
    for p in body["players"]:
        stats = p.get("stats") or {}
        r = {"fp_id": int(p["fpid"]), "name": p.get("name"), "team": p.get("team_id"),
             "position": p.get("position_id"), "fp_pts_ppr": _f(stats.get("points_ppr"))}
        for k, v in stats.items():
            if k in STAT_MAP:
                r[STAT_MAP[k]] = _f(v)
            elif k not in STAT_IGNORED and k != "points_ppr":
                unknown.add(k)
        rows.append(r)
    if unknown:
        warnings.append(f"projections: unknown stat keys ignored: {sorted(unknown)}")
    df = pd.DataFrame(rows)
    for c in STAT_COLUMNS:
        if c not in df:
            df[c] = 0.0
    df[STAT_COLUMNS] = df[STAT_COLUMNS].fillna(0.0)
    bad = df[~df["position"].isin(POSITIONS)]
    if len(bad):
        raise IngestError(f"projections: unexpected positions {sorted(bad['position'].unique())}")
    if df["fp_id"].duplicated().any():
        raise IngestError(f"projections: duplicate fpid {df.loc[df['fp_id'].duplicated(), 'fp_id'].tolist()}")
    return df


def _parse_opp(s: str | None):
    s = (s or "").strip()
    if s.startswith("vs."):
        return True
    if s.startswith("at ") or s.startswith("@"):
        return False
    return None


def ecr_frame(bodies: dict) -> tuple[pd.DataFrame, dict]:
    rows, hdr = [], {}
    for pos in POSITIONS:
        b = bodies[f"ecr_{pos}"]
        hdr[pos] = {"total_experts": b.get("total_experts"), "last_updated_ts": b.get("last_updated_ts"),
                    "count": b.get("count")}
        for p in b["players"]:
            rows.append({
                "fp_id": int(p["player_id"]), "ecr_position": pos, "ecr_team": p.get("player_team_id"),
                "short_name": p.get("player_short_name"),
                "ecr_rank": int(p["rank_ecr"]), "ecr_best": _f(p.get("rank_min")), "ecr_worst": _f(p.get("rank_max")),
                "ecr_avg": _f(p.get("rank_ave")), "ecr_std": _f(p.get("rank_std")),
                "opp": p.get("player_opponent_id") or None, "home": _parse_opp(p.get("player_opponent")),
                "kickoff_ts": int(p["player_game_kickoff_ts"]) if p.get("player_game_kickoff_ts") else None,
                "game_status": p.get("player_game_status"),
                "bye_week": int(p["player_bye_week"]) if str(p.get("player_bye_week") or "").isdigit() else None,
            })
    df = pd.DataFrame(rows)
    if df["fp_id"].duplicated().any():
        raise IngestError(f"ecr: player in more than one position: {df.loc[df['fp_id'].duplicated(), 'fp_id'].tolist()}")
    return df, hdr


def games_frame(ecr: pd.DataFrame, warnings: list) -> pd.DataFrame:
    """team -> opp, home, kickoff, from ECR rows (majority vote per team)."""
    g = ecr.dropna(subset=["opp"])
    out = {}
    for team, grp in g.groupby("ecr_team"):
        opp = grp["opp"].mode().iat[0]
        home = grp["home"].mode().iat[0] if grp["home"].notna().any() else None
        kick = grp["kickoff_ts"].mode().iat[0] if grp["kickoff_ts"].notna().any() else None
        if grp["opp"].nunique() > 1:
            warnings.append(f"games: {team} has conflicting opponents {sorted(grp['opp'].unique())}")
        out[team] = {"opp": opp, "home": home, "kickoff_ts": kick,
                     "game_status": grp["game_status"].mode().iat[0] if grp["game_status"].notna().any() else None}
    games = pd.DataFrame.from_dict(out, orient="index")
    games.index.name = "team"
    for team, r in games.iterrows():
        o = r["opp"]
        if o not in games.index:
            warnings.append(f"games: {team} opponent {o} has no ECR rows")
        elif games.at[o, "opp"] != team:
            warnings.append(f"games: asymmetric pairing {team}->{o}->{games.at[o, 'opp']}")
    return games


def injury_frame(body: dict, priors: dict, warnings: list) -> pd.DataFrame:
    smap = priors["injury"]["status_map"]
    rows, unknown = [], set()
    for x in body["injuries"]:
        code = smap.get(x.get("status")) or smap.get(x.get("status_short"))
        if code is None and (x.get("status") or x.get("status_short")):
            unknown.add(f"{x.get('status')}/{x.get('status_short')}")
        practice = "/".join(str(x.get(k) or "-") for k in ("practice_1", "practice_2", "practice_3"))
        rows.append({"fp_id": int(x["player_id"]), "injury_status": code, "injury_status_raw": x.get("status"),
                     "injury_type": x.get("injury_type") or None, "practice": practice,
                     "api_p_play": _f(x.get("probability_of_playing")),
                     "injury_updated": x.get("injury_update_date"), "prob_updated": x.get("probability_updated")})
    if unknown:
        warnings.append(f"injuries: unmapped statuses treated as Q: {sorted(unknown)}")
    df = pd.DataFrame(rows, columns=["fp_id", "injury_status", "injury_status_raw", "injury_type", "practice",
                                     "api_p_play", "injury_updated", "prob_updated"])
    return df.drop_duplicates("fp_id", keep="first")


def probability_of_playing(status: str | None, api_p: float, raw_status: str | None, priors: dict) -> tuple[float, str]:
    inj = priors["injury"]
    if status in inj["hard_status_miss"]:
        return 1.0 - float(inj["hard_status_miss"][status]), "status"
    if status is None and raw_status:          # unmapped designation -> treat as Q
        status = "Q"
    if api_p == api_p and inj.get("use_api_probability", True):   # not NaN
        return float(np.clip(api_p, 0.0, 1.0)), "api"
    return 1.0 - float(inj["default_miss"][status or "NONE"]), "default"


# --------------------------------------------------------------------------- #

def build_player_table(bodies: dict, season: int, week: int, priors: dict) -> tuple[pd.DataFrame, dict]:
    validate(bodies, season, week)
    warnings: list[str] = []
    counts: dict = {}

    proj = projections_frame(bodies["projections"], warnings)
    ecr, ecr_hdr = ecr_frame(bodies)
    games = games_frame(ecr, warnings)
    counts["projection_rows"] = len(proj)
    counts["ecr_rows"] = len(ecr)
    counts["games"] = len(games) // 2

    # ECR without projection -> dropped.
    no_proj = ecr[~ecr["fp_id"].isin(proj["fp_id"])]
    counts["dropped_ecr_without_projection"] = len(no_proj)

    df = proj.merge(ecr.drop(columns=["opp", "home", "kickoff_ts", "game_status"]), on="fp_id", how="left")
    mism = df[df["ecr_position"].notna() & (df["ecr_position"] != df["position"])]
    if len(mism):
        warnings.append(f"position mismatch projections vs ECR: {mism[['name', 'position', 'ecr_position']].values.tolist()}")
    tmis = df[df["ecr_team"].notna() & (df["ecr_team"] != df["team"])]
    if len(tmis):
        warnings.append(f"team mismatch projections vs ECR (projection team kept): "
                        f"{tmis[['name', 'team', 'ecr_team']].values.tolist()}")

    # Projection without ECR -> keep only above floor, impute rank after the last ranked player.
    df["ecr_imputed"] = df["ecr_rank"].isna()
    abs_floor = float(priors["pool"]["no_ecr_abs_floor"])
    keep = pd.Series(True, index=df.index)
    for pos in POSITIONS:
        m = df["position"] == pos
        ranked = df[m & ~df["ecr_imputed"]]
        floor = max(abs_floor, float(ranked["fp_pts_ppr"].min()) if len(ranked) else abs_floor)
        cand = df[m & df["ecr_imputed"]]
        drop = cand[cand["fp_pts_ppr"] < floor].index
        keep[drop] = False
        kept = cand.drop(index=drop).sort_values("fp_pts_ppr", ascending=False)
        base = int(ranked["ecr_rank"].max()) if len(ranked) else 0
        df.loc[kept.index, "ecr_rank"] = np.arange(base + 1, base + 1 + len(kept))
        df.loc[kept.index, "ecr_avg"] = df.loc[kept.index, "ecr_rank"]
    counts["dropped_no_ecr_below_floor"] = int((~keep).sum())
    df = df[keep].copy()

    # Game info by team; teams without a game (bye, FA) are not in the slate.
    df = df.join(games, on="team")
    no_game = df[df["opp"].isna()]
    counts["dropped_no_game"] = len(no_game)
    if len(no_game):
        counts["dropped_no_game_teams"] = sorted(no_game["team"].unique().tolist())
    df = df[df["opp"].notna()].copy()
    counts["kept_no_ecr_imputed"] = int(df["ecr_imputed"].sum())

    # Injuries.
    inj = injury_frame(bodies["injuries"], priors, warnings)
    df = df.merge(inj, on="fp_id", how="left")
    pp = [probability_of_playing(s if isinstance(s, str) else None, a, r if isinstance(r, str) else None, priors)
          for s, a, r in zip(df["injury_status"], df["api_p_play"], df["injury_status_raw"])]
    df["p_play"] = [p for p, _ in pp]
    df["p_play_source"] = [s for _, s in pp]
    counts["p_play_source"] = df["p_play_source"].value_counts().to_dict()
    counts["injury_status"] = df["injury_status"].fillna("NONE").value_counts().to_dict()

    # Names from the directory where ECR has none.
    directory = {int(p["player_id"]): p for p in bodies["players"].get("players", [])}
    missing_dir = [int(i) for i in df["fp_id"] if int(i) not in directory]
    if missing_dir:
        warnings.append(f"{len(missing_dir)} player ids not in /players directory: {missing_dir[:10]}")
    df["short_name"] = [s if isinstance(s, str) and s else (directory.get(int(i), {}).get("short_name") or n)
                        for s, i, n in zip(df["short_name"], df["fp_id"], df["name"])]

    df["ecr_rank"] = df["ecr_rank"].astype(int)
    df["ecr_tier"] = assign_tiers(df, priors["tiers"])
    df = df.sort_values(["position", "ecr_rank"], key=lambda s: s.map(POSITIONS.index) if s.name == "position" else s)
    df = df.drop(columns=["ecr_position", "ecr_team"]).set_index("fp_id")
    if df.index.duplicated().any():
        raise IngestError("duplicate fp_id after merge")
    counts["final_players"] = len(df)
    counts["by_position"] = df["position"].value_counts().reindex(POSITIONS).fillna(0).astype(int).to_dict()

    zero_mean = df[(df["fp_pts_ppr"] <= 0) & ~df["ecr_imputed"]]
    if len(zero_mean):
        warnings.append(f"{len(zero_mean)} ECR-ranked players project 0 points: "
                        f"{zero_mean['name'].head(8).tolist()}")

    inj_times = [t for t in inj["prob_updated"].tolist() + inj["injury_updated"].tolist() if isinstance(t, str) and t]
    ecr_ts = [h["last_updated_ts"] for h in ecr_hdr.values() if h.get("last_updated_ts")]
    meta = {
        "season": season, "week": week, "counts": counts, "warnings": warnings,
        "freshness": {
            "ecr_last_updated_utc": datetime.fromtimestamp(min(ecr_ts), timezone.utc).isoformat() if ecr_ts else None,
            "ecr_total_experts": {p: h["total_experts"] for p, h in ecr_hdr.items()},
            "injuries_latest_update": max(inj_times) if inj_times else None,
            "projections_last_updated": bodies["projections"].get("last_updated"),
        },
        "games": games.reset_index().to_dict(orient="records"),
        # the whole injury feed, including players dropped above (no projection this week): the
        # playoff build keeps an injured player who is out now but may play in the postseason
        "injuries": {str(int(i)): [c if isinstance(c, str) else None, t if isinstance(t, str) else None]
                     for i, c, t in zip(inj["fp_id"], inj["injury_status"], inj["injury_type"])},
    }
    return df, meta
