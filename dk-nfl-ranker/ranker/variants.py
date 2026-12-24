"""Pre-rank lists for every ranking-settings combination, so the site can switch instantly.

    python -m ranker.variants [--out out] [--workers N]

ranker.schedule starts this in the background after each successful build. For every unlocked
slate of the build it re-runs the optimizer once per setting combination other than the
default (settings.py: 4 ceilings x 3 volatilities x 2 injury sources = 24, the default already
published by the build), and writes into the slate's directory:

    variants/<key>.json         per player: id, pre_rank, tier, pos_tier, my_share, my_median_pick, mean, p50,
                                p90, p99, p_play, rank_change   (key = ceiling.volatility.injuries)
    variants/sims-<vol>.<inj>.bin, thr-<vol>.<inj>.bin
                                the live tab's sims and top-1% cutoffs for settings that change
                                projections (same layout as sims.bin / thresholds.bin)
    variants.json               index: build id, keys done, keys total

Every variant uses the build's snapshot (no API calls), the build's field ADP and the build's
sim seed, so it differs from the default list only through the setting. Lists appear one by
one; a later build stops this process (schedule.stop_variants) and the build-id check below
keeps a stale run from writing into a newer build.
"""

from __future__ import annotations

import argparse
import fcntl
import itertools
import json
import os
import signal
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import settings as S
from .autopick import build_list, field_thresholds
from .config import ROOT, load_priors
from .contest import load_contest
from .export import write_bin
from .ingest import ingest
from .sim import prepare, simulate

DEFAULT_KEY = None          # set below
ROW_FIELDS = ["pre_rank", "my_share", "my_median_pick", "mean", "p50", "p90", "p99", "p_play"]


def key(s: dict) -> str:
    return ".".join(s[k] for k in S.SCHEMA)


DEFAULT_KEY = key(S.defaults())


def groups() -> list[tuple[dict, list[str]]]:
    """(settings that change projections, the ceilings to optimize for), most likely used first:
    the default projections first, then one changed setting, then two."""
    other = [k for k in S.SCHEMA if k != "ceiling"]
    combos = [dict(zip(other, v)) for v in itertools.product(*(S.SCHEMA[k]["options"] for k in other))]
    d = S.defaults()
    combos.sort(key=lambda c: sum(c[k] != d[k] for k in other))
    ceilings = list(S.SCHEMA["ceiling"]["options"])
    return [(c, [x for x in ceilings if key({**c, "ceiling": x}) != DEFAULT_KEY]) for c in combos]


def group_tag(c: dict) -> str:
    if "volatility" in c and len(c) == 1:
        return c["volatility"]
    return ".".join(c[k] for k in S.SCHEMA if k != "ceiling")


def build_id(slate_dir: Path) -> str | None:
    try:
        return json.loads((slate_dir / "meta.json").read_text()).get("built_utc")
    except (OSError, ValueError):
        return None


def _write(path: Path, data: bytes | str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data if isinstance(data, bytes) else data.encode())
    os.replace(tmp, path)


def _mark_done(slate_dir: Path, bid: str, done: dict) -> bool:
    """Add finished keys to variants.json, under a file lock; False if the build changed."""
    with open(slate_dir / ".variants.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if build_id(slate_dir) != bid:
            return False
        f = slate_dir / "variants.json"
        try:
            idx = json.loads(f.read_text())
        except (OSError, ValueError):
            idx = {}
        if idx.get("build") != bid:
            return False
        idx["done"].update(done)
        idx["updated_utc"] = datetime.now(timezone.utc).isoformat()
        _write(f, json.dumps(idx))
        return True


def _mark_error(job: dict, msg: str) -> None:
    slate_dir = Path(job["dir"])
    with open(slate_dir / ".variants.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        f = slate_dir / "variants.json"
        try:
            idx = json.loads(f.read_text())
        except (OSError, ValueError):
            return
        if idx.get("build") != job["build"]:
            return
        idx.setdefault("errors", {})[group_tag(job["group"])] = msg[-500:]
        _write(f, json.dumps(idx))


def run_group_safe(job: dict) -> list[str]:
    """run_group, with a failure recorded in variants.json (the page shows it) instead of lost."""
    import traceback
    try:
        return run_playoff_group(job) if job.get("kind") == "playoffs" else run_group(job)
    except Exception as e:                 # noqa: BLE001
        traceback.print_exc()
        _mark_error(job, f"{type(e).__name__}: {e}")
        return []


def run_group(job: dict) -> list[str]:
    """One projection setting (volatility x injuries) of one slate: sims once, then one optimized
    list per ceiling. Runs in a worker process."""
    slate_dir = Path(job["dir"])
    bid, c = job["build"], job["group"]
    log = (lambda m: print(f"[{slate_dir.name} {group_tag(c)}] {m}", flush=True))
    try:
        os.nice(10)
    except OSError:
        pass
    meta = json.loads((slate_dir / "meta.json").read_text())
    if meta.get("built_utc") != bid:
        return []
    base = json.loads((slate_dir / "players.json").read_text())
    ids = [int(p["id"]) for p in base]
    contest = load_contest(meta["contest"]["name"])
    if meta["contest"].get("pod_size"):            # the room size this slate was built for
        contest = replace(contest, pod_size=int(meta["contest"]["pod_size"]))
    priors = S.apply(job.get("priors") or load_priors(), {**S.defaults(), **c})
    full, _nm, _snap = ingest(from_snapshot=Path(meta["freshness"]["snapshot"]), priors=priors, write=False)
    # the build's pool order (full-table order), so the default projections reproduce its sims exactly
    idset = set(ids)
    pool = prepare(full, [i for i in full.index if i in idset], contest.scoring, priors)
    seed = int(meta["sim"]["seed"])
    P = simulate(pool, contest.scoring, priors, seed=seed).points
    P_rank = simulate(pool, contest.scoring, priors, seed=seed + 7, correlated=False).points
    by_id = {int(p["id"]): p for p in base}
    adp = np.array([by_id[i]["field_adp"] for i in pool.index], float)
    order = {i: k for k, i in enumerate(pool.index)}
    default_list = [order[i] for i in ids if i in order]
    positions = pool["position"].to_numpy()
    n_pub = min(int(meta["files"]["sims"]["shape"][0]), P.shape[0])
    stats = {"mean": P.mean(0), "p50": np.percentile(P, 50, axis=0), "p90": np.percentile(P, 90, axis=0),
             "p99": np.percentile(P, 99, axis=0)}
    out_dir = slate_dir / "variants"
    prev_dir = slate_dir / "variants_prev"
    written, pods = [], None
    for ceiling in job["ceilings"]:
        k = key({**c, "ceiling": ceiling})
        prev = None
        try:
            old = json.loads((prev_dir / f"{k}.json").read_text())
            prev_rank = {int(r["id"]): r["pre_rank"] for r in old}
            prev = [order[i] for i in sorted(prev_rank, key=prev_rank.get) if i in order]
        except (OSError, ValueError, KeyError):
            prev_rank = {}
        cfg = {**priors["autopick"], "time_budget_s": float(priors["autopick"].get("variant_time_budget_s", 120))}
        target = S.TARGET[ceiling]
        ap = build_list(pool, P_rank, replace(contest, target_percentile=target), adp, cfg, seed + 1,
                        prev_list=prev or default_list, log=None, real_adp=meta.get("dk_adp") is not None)
        pods = ap.pods
        rows = []
        for j, i in enumerate(pool.index):
            r = {"id": int(i), "pre_rank": int(ap.table.at[i, "pre_rank"]),
                 "tier": int(ap.table.at[i, "tier"]), "pos_tier": int(ap.table.at[i, "pos_tier"]),
                 "my_share": float(ap.table.at[i, "my_share"]),
                 "my_median_pick": (None if np.isnan(ap.table.at[i, "my_median_pick"])
                                    else float(ap.table.at[i, "my_median_pick"])),
                 "p_play": round(float(pool.at[i, "p_play"]), 4)}
            for s, v in stats.items():
                r[s] = round(float(v[j]), 2)
            pr = prev_rank.get(int(i))
            r["rank_change"] = None if pr is None else int(pr) - r["pre_rank"]
            rows.append(r)
        if build_id(slate_dir) != bid:
            return written
        out_dir.mkdir(exist_ok=True)
        _write(out_dir / f"{k}.json", json.dumps(rows, separators=(",", ":")))
        sc = ap.scorecard
        info = {"p_top": sc["held_out"][sc["published"]]["p_top1"], "target": target, "published": sc["published"]}
        tag = group_tag(c)
        if tag != group_tag(S.defaults()) and not (out_dir / f"sims-{tag}.bin").exists():
            # the live tab's sims for these projections, in players.json column order
            cols = [order[i] if i in order else None for i in ids]
            Pp = np.zeros((n_pub, len(ids)), np.float32)
            for j, cj in enumerate(cols):
                if cj is not None:
                    Pp[:, j] = P[:n_pub, cj]
            T = field_thresholds(pods, P, positions, contest)[:n_pub]
            write_bin(out_dir / f"sims-{tag}.bin.tmp", Pp)
            os.replace(out_dir / f"sims-{tag}.bin.tmp", out_dir / f"sims-{tag}.bin")
            write_bin(out_dir / f"thr-{tag}.bin.tmp", T)
            os.replace(out_dir / f"thr-{tag}.bin.tmp", out_dir / f"thr-{tag}.bin")
            info["sims"] = f"variants/sims-{tag}.bin"
            info["thresholds"] = f"variants/thr-{tag}.bin"
        elif tag != group_tag(S.defaults()):
            info["sims"] = f"variants/sims-{tag}.bin"
            info["thresholds"] = f"variants/thr-{tag}.bin"
        info["file"] = f"variants/{k}.json"
        if not _mark_done(slate_dir, bid, {k: info}):
            return written
        written.append(k)
        log(f"{k}: {sc['published']} list, held-out P(top {100 * target:g}%) "
            f"{info['p_top']:.2f}%, {sc['seconds']} s")
    return written


# --------------------------------------------------------------------------- #
# playoff best ball: tournament x volatility
# --------------------------------------------------------------------------- #

def playoff_groups(meta: dict) -> tuple[str, list[tuple[str, list[str]]]]:
    """(default key, [(volatility, tournaments to optimize)]) for a playoffs build."""
    sch = meta["settings_schema"]
    dflt = S.playoff_key(meta["settings"]["tournament"]["value"], meta["settings"]["volatility"]["value"])
    tours = list(sch["tournament"]["options"])
    vols = sorted(sch["volatility"]["options"], key=lambda v: v != meta["settings"]["volatility"]["value"])
    return dflt, [(v, [t for t in tours if S.playoff_key(t, v) != dflt]) for v in vols]


def run_playoff_group(job: dict) -> list[str]:
    """One volatility of a playoffs build: inputs once, then one list per tournament."""
    from . import futures, playoffs
    slate_dir = Path(job["dir"])
    bid, vol = job["build"], job["group"]["volatility"]
    log = (lambda m: print(f"[{slate_dir.name} {vol}] {m}", flush=True))
    try:
        os.nice(10)
    except OSError:
        pass
    meta = json.loads((slate_dir / "meta.json").read_text())
    if meta.get("built_utc") != bid:
        return []
    base = json.loads((slate_dir / "players.json").read_text())
    ids = [int(p["id"]) for p in base]
    priors = S.apply(job.get("priors") or load_priors(), {**S.defaults(), "volatility": vol})
    data_dir = Path(job.get("data_dir") or ROOT / "data")
    full, nm, _snap = ingest(from_snapshot=Path(meta["freshness"]["snapshot"]), priors=priors, write=False)
    offers = futures.load_file(data_dir, (meta.get("futures") or {}).get("file") or "")
    if offers is None:
        raise RuntimeError("the build's team futures file is gone")
    built = datetime.fromisoformat(bid)
    ctx = playoffs.inputs(full, nm, priors, data_dir, built, offers, meta.get("futures"), int(meta["sim"]["seed"]),
                          fixed_adp={int(p["id"]): p["field_adp"] for p in base}, write_cache=False)
    pool, P = ctx["pool"], ctx["P"]
    order = {i: k for k, i in enumerate(pool.index)}
    default_list = [order[i] for i in ids if i in order]
    stats = {"mean": P.mean(0), "p50": np.percentile(P, 50, axis=0), "p90": np.percentile(P, 90, axis=0),
             "p99": np.percentile(P, 99, axis=0)}
    rm = ctx["RP"].mean(1)
    tours = {t.id: t for t in playoffs.load_tournaments(ctx["contest"])}
    out_dir, prev_dir = slate_dir / "variants", slate_dir / "variants_prev"
    written = []
    for tid in job["ceilings"]:
        k = S.playoff_key(tid, vol)
        prev = None
        try:
            old = json.loads((prev_dir / f"{k}.json").read_text())
            prev_rank = {int(r["id"]): r["pre_rank"] for r in old}
            prev = [order[i] for i in sorted(prev_rank, key=prev_rank.get) if i in order]
        except (OSError, ValueError, KeyError):
            prev_rank = {}
        if meta.get("model_fp") != meta.get("prev_model_fp"):
            prev = None                  # last build's variant lists came from another model
        ap, obj, _ = playoffs.optimize_for(ctx, priors, tours[tid], prev or default_list, None,
                                           float(priors["autopick"].get("variant_time_budget_s", 120)),
                                           real_adp_used=meta.get("dk_adp") is not None)
        rows = []
        for j, i in enumerate(pool.index):
            r = {"id": int(i), "pre_rank": int(ap.table.at[i, "pre_rank"]),
                 "tier": int(ap.table.at[i, "tier"]), "pos_tier": int(ap.table.at[i, "pos_tier"]),
                 "my_share": float(ap.table.at[i, "my_share"]),
                 "my_median_pick": (None if np.isnan(ap.table.at[i, "my_median_pick"])
                                    else float(ap.table.at[i, "my_median_pick"])),
                 "round_means": [round(float(x), 2) for x in rm[:, j]]}
            for s_, v in stats.items():
                r[s_] = round(float(v[j]), 2)
            pr = prev_rank.get(int(i))
            r["rank_change"] = None if pr is None else int(pr) - r["pre_rank"]
            rows.append(r)
        if build_id(slate_dir) != bid:
            return written
        out_dir.mkdir(exist_ok=True)
        _write(out_dir / f"{k}.json", json.dumps(rows, separators=(",", ":")))
        sc = ap.scorecard
        rep_ = sc["held_out"][sc["published"]].get("report") or {}
        info = {"file": f"variants/{k}.json", "published": sc["published"],
                "expected_return": rep_.get("expected_return"), "report": rep_,
                "tournament": tours[tid].describe()}
        if not _mark_done(slate_dir, bid, {k: info}):
            return written
        written.append(k)
        log(f"{k}: {sc['published']} list, held-out expected return {rep_.get('expected_return')}x, {sc['seconds']} s")
    return written


def jobs_for(out_root: Path, now: float) -> list[dict]:
    try:
        idx = json.loads((out_root / "index.json").read_text())
    except (OSError, ValueError):
        return []
    jobs = []
    for s in idx.get("slates", []):
        d = out_root / s["dir"]
        if s.get("lock_ts") and now >= s["lock_ts"] or not (d / "meta.json").exists():
            continue
        bid = build_id(d)
        f = d / "variants.json"
        try:
            cur = json.loads(f.read_text())
        except (OSError, ValueError):
            cur = {}
        try:
            meta = json.loads((d / "meta.json").read_text())
        except (OSError, ValueError):
            continue
        if meta.get("kind") == "playoffs":
            dflt, grp = playoff_groups(meta)
            if cur.get("build") != bid:
                cur = {"build": bid, "default": dflt, "total": 1 + sum(len(t) for _, t in grp),
                       "done": {dflt: {"file": "players.json"}}, "started_utc": datetime.now(timezone.utc).isoformat()}
            cur.pop("errors", None)
            _write(f, json.dumps(cur))
            for vol, ts in grp:
                todo = [t for t in ts if S.playoff_key(t, vol) not in cur["done"]]
                if todo:
                    jobs.append({"dir": str(d), "build": bid, "group": {"volatility": vol}, "ceilings": todo,
                                 "kind": "playoffs"})
            continue
        if cur.get("build") != bid:
            keys = [key({**c, "ceiling": x}) for c, xs in groups() for x in xs]
            cur = {"build": bid, "default": DEFAULT_KEY, "total": len(keys) + 1,
                   "done": {DEFAULT_KEY: {"file": "players.json"}},
                   "started_utc": datetime.now(timezone.utc).isoformat()}
        cur.pop("errors", None)            # retried in this run
        _write(f, json.dumps(cur))
        for c, xs in groups():
            todo = [x for x in xs if key({**c, "ceiling": x}) not in cur["done"]]
            if todo:
                jobs.append({"dir": str(d), "build": bid, "group": c, "ceilings": todo})
    # index.json is sorted by lock time: the soonest-locking slate first, then by group priority
    return jobs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "out")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args(argv)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    jobs = jobs_for(a.out, time.time())
    print(f"=== {datetime.now(timezone.utc).isoformat()} variants: {len(jobs)} jobs, {a.workers} workers", flush=True)
    if not jobs:
        return 0
    t0 = time.time()
    n = 0
    if a.workers <= 1:
        for j in jobs:
            n += len(run_group_safe(j))
    else:
        with ProcessPoolExecutor(a.workers) as ex:
            for f in as_completed([ex.submit(run_group_safe, j) for j in jobs]):
                n += len(f.result())
    print(f"=== variants done: {n} lists in {time.time() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
