"""DraftKings pre-draft rankings file: real Battle Royale ADP in, DK-format ranking out.

DK's contest page offers a pre-draft rankings CSV (ID, Name, Position, ADP, Team, plus an
instructions column). You download it and upload it on the site (POST /api/adp, saved to
data/adp/<slate>.csv). The build then:
  * drafts the simulated field from DK's ADP instead of the ECR-based model ADP. Players DK
    lists without an ADP go after every player with one, in model-ADP order;
  * writes dk_rankings.csv: the same file with rows in pre_rank order. Upload it to DK
    yourself. Nothing here talks to DraftKings.

DK ids differ from FantasyPros ids; players are matched on normalized name and position,
then on last name and team.
"""

from __future__ import annotations

import csv
import io
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED = ("ID", "Name", "Position", "ADP", "Team")
SUFFIX = re.compile(r"\b(jr|sr|ii|iii|iv|v)\b\.?")
MAX_BYTES = 2_000_000
SLATE_RE = re.compile(r"^[a-z0-9_-]{1,32}$")


class ADPError(ValueError):
    pass


def norm(name: str) -> str:
    return re.sub(r"[^a-z]", "", SUFFIX.sub("", str(name).lower()))


def parse(text: str) -> pd.DataFrame:
    """Rows of a DK pre-draft rankings CSV, in file order. Raises ADPError on a bad file."""
    if len(text.encode()) > MAX_BYTES:
        raise ADPError("file too large")
    rows = list(csv.reader(io.StringIO(text.lstrip("﻿"))))
    if not rows:
        raise ADPError("empty file")
    head = [h.strip() for h in rows[0]]
    if any(c not in head for c in REQUIRED):
        raise ADPError(f"not a DraftKings pre-draft rankings file (need columns {', '.join(REQUIRED)})")
    ix = {c: head.index(c) for c in REQUIRED}
    out = []
    for r in rows[1:]:
        if len(r) <= max(ix.values()) or not r[ix["ID"]].strip():
            continue
        try:
            pid = int(r[ix["ID"]].strip())
        except ValueError:
            raise ADPError(f"bad ID {r[ix['ID']]!r}")
        a = r[ix["ADP"]].strip()
        try:
            adp = float(a) if a else np.nan
        except ValueError:
            raise ADPError(f"bad ADP {a!r} for {r[ix['Name']]}")
        out.append({"ID": pid, "Name": r[ix["Name"]].strip(), "Position": r[ix["Position"]].strip(),
                    "ADP": adp, "Team": r[ix["Team"]].strip()})
    df = pd.DataFrame(out)
    if df.empty or df["ADP"].notna().sum() < 10:
        raise ADPError("file has fewer than 10 players with an ADP")
    if df["ID"].duplicated().any():
        raise ADPError("duplicate player IDs")
    return df


def match(dk: pd.DataFrame, pool: pd.DataFrame) -> pd.Series:
    """DK row index for each pool row (NaN = not in the DK file)."""
    def unique(keys: pd.Series) -> dict:
        c = keys.value_counts()
        return {k: i for i, k in zip(keys.index, keys) if c[k] == 1}
    by_name = unique(dk["Name"].map(norm) + "|" + dk["Position"])
    by_last = unique(dk["Name"].str.split().str[-1].map(norm) + "|" + dk["Team"] + "|" + dk["Position"])
    out = {}
    for idx, r in pool.iterrows():
        k = norm(r["name"]) + "|" + str(r["position"])
        k2 = norm(str(r["name"]).split()[-1]) + "|" + str(r["team"]) + "|" + str(r["position"])
        if k in by_name:
            out[idx] = by_name[k]
        elif k2 in by_last:
            out[idx] = by_last[k2]
    return pd.Series(out, dtype=float).reindex(pool.index)


def adp_rank(pool: pd.DataFrame, dk: pd.DataFrame, rows: pd.Series, model_adp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(ADP rank 1..N in pool order, DK ADP value or NaN). Players with a DK ADP come first in
    ADP order; the rest follow in model-ADP order."""
    val = np.array([dk.at[int(i), "ADP"] if pd.notna(i) else np.nan for i in rows], float)
    has = np.isfinite(val)
    key = np.where(has, val, 1e6 + model_adp)
    order = np.lexsort((model_adp, key))
    rank = np.empty(len(pool))
    rank[order] = np.arange(1, len(pool) + 1)
    return rank, val


def rankings_csv(dk: pd.DataFrame, rows: pd.Series, pre_rank: np.ndarray) -> str:
    """DK's file with rows reordered: pool players by pre_rank, then DK rows we did not rank
    in DK's own order."""
    ranked = [int(rows.iloc[k]) for k in np.argsort(pre_rank) if pd.notna(rows.iloc[k])]
    seen = set(ranked)
    order = ranked + [i for i in dk.index if i not in seen]
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(REQUIRED)
    for i in order:
        r = dk.loc[i]
        w.writerow([int(r["ID"]), r["Name"], r["Position"], "" if pd.isna(r["ADP"]) else r["ADP"], r["Team"]])
    return buf.getvalue()


def template_json(dk: pd.DataFrame, rows: pd.Series) -> str:
    """DK's file as JSON rows in DK's order, each with the matched pool player id (or null), so the
    page can write the same CSV in the order of whichever list is selected."""
    pid = {int(v): int(k) for k, v in rows.items() if pd.notna(v)}
    out = [{"ID": int(r["ID"]), "Name": r["Name"], "Position": r["Position"],
            "ADP": None if pd.isna(r["ADP"]) else float(r["ADP"]), "Team": r["Team"], "pid": pid.get(int(i))}
           for i, r in dk.iterrows()]
    return json.dumps({"columns": list(REQUIRED), "rows": out}, separators=(",", ":"))


# --------------------------------------------------------------------------- storage

def adp_dir(data_dir: Path) -> Path:
    return Path(data_dir) / "adp"


def save(data_dir: Path, slate: str, text: str, now: float | None = None) -> dict:
    if not SLATE_RE.match(slate or ""):
        raise ADPError("bad slate id")
    df = parse(text)
    d = adp_dir(data_dir)
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / f".{slate}.csv.tmp"
    tmp.write_text(text)
    tmp.replace(d / f"{slate}.csv")
    info = {"slate": slate, "uploaded_ts": now or time.time(), "rows": int(len(df)),
            "with_adp": int(df["ADP"].notna().sum())}
    (d / f"{slate}.json").write_text(json.dumps(info))
    return info


def load(data_dir: Path, slate: str) -> tuple[pd.DataFrame, dict] | None:
    d = adp_dir(data_dir)
    f = d / f"{slate}.csv"
    if not f.exists():
        return None
    try:
        info = json.loads((d / f"{slate}.json").read_text())
    except (OSError, ValueError):
        info = {"uploaded_ts": f.stat().st_mtime}
    return parse(f.read_text()), info
