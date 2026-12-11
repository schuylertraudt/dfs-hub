import copy
import csv
import gzip
import io
import json
from pathlib import Path

import numpy as np
import pytest

from ranker import dk_adp
from ranker.config import load_priors
from ranker.contest import load_contest
from ranker.field import field_adp
from ranker.normalize import build_player_table
from ranker.sim import prepare, simulate
from ranker.slate import build_slates, slate_players

FIX = Path(__file__).parent / "fixtures"
TEXT = (FIX / "dk_predraft_main.csv").read_text()
BR = load_contest("dk_battle_royale")


@pytest.fixture(scope="module")
def pool():
    pri = copy.deepcopy(load_priors())
    pri["sim"]["n_sims"] = 300
    fx = json.loads(gzip.decompress((FIX / "fp_2026_w14.json.gz").read_bytes()))
    df, meta = build_player_table(copy.deepcopy(fx["bodies"]), 2026, 14, pri)
    sl = build_slates(meta["games"], ["main"])[0][0]
    p = prepare(df, slate_players(df[df["position"].isin(BR.positions)], sl).index, BR.scoring, pri)
    P = simulate(p, BR.scoring, pri, seed=1).points
    return p, field_adp(p, P.mean(0), BR)


def test_parse_dk_file():
    df = dk_adp.parse(TEXT)
    assert list(df.columns) == ["ID", "Name", "Position", "ADP", "Team"]
    assert len(df) == 600 and df["ADP"].notna().sum() == 96
    assert df.iloc[0]["Name"] == "Jaxon Smith-Njigba" and df.iloc[0]["ID"] == 1214087


@pytest.mark.parametrize("bad", ["", "a,b\n1,2\n", "ID,Name,Position,ADP,Team\n1,x,QB,,SEA\n"])
def test_parse_rejects_bad_files(bad):
    with pytest.raises(dk_adp.ADPError):
        dk_adp.parse(bad)


def test_match_and_rank(pool):
    p, model = pool
    dk = dk_adp.parse(TEXT)
    rows = dk_adp.match(dk, p)
    ranked = dk.index[dk["ADP"].notna()]
    assert rows.dropna().astype(int).isin(ranked).sum() >= 0.9 * len(ranked)
    rank, val = dk_adp.adp_rank(p, dk, rows, model)
    assert sorted(rank) == list(range(1, len(p) + 1))
    has = np.isfinite(val)
    assert rank[has].max() < rank[~has].min()                 # every DK-ADP player before the rest
    o = np.argsort(rank[has])
    assert (np.diff(val[has][o]) >= 0).all()                   # in DK ADP order


def test_rankings_csv_reorders_dk_file(pool):
    p, model = pool
    dk = dk_adp.parse(TEXT)
    rows = dk_adp.match(dk, p)
    pre = np.arange(len(p), 0, -1)                              # reverse pool order
    out = list(csv.reader(io.StringIO(dk_adp.rankings_csv(dk, rows, pre))))
    assert out[0] == ["ID", "Name", "Position", "ADP", "Team"]
    ids = [int(r[0]) for r in out[1:]]
    assert sorted(ids) == sorted(dk["ID"])                      # every DK player, once
    first = rows.iloc[np.argsort(pre)].dropna().astype(int)
    assert ids[:len(first)] == [int(dk.at[i, "ID"]) for i in first]


def test_save_and_load(tmp_path):
    info = dk_adp.save(tmp_path, "main", TEXT, now=123.0)
    assert info["with_adp"] == 96 and info["uploaded_ts"] == 123.0
    df, info2 = dk_adp.load(tmp_path, "main")
    assert len(df) == 600 and info2["uploaded_ts"] == 123.0
    assert dk_adp.load(tmp_path, "primetime") is None
    with pytest.raises(dk_adp.ADPError):
        dk_adp.save(tmp_path, "../x", TEXT)
