# dk-nfl-ranker

Pre-draft rankings and live draft assistant for DraftKings NFL snake drafts. FantasyPros API v2 is the only data source.

Phase 0 (API verification): `python -m scripts.phase0_verify` from this directory, with `FP_API_KEY` in `.env`.
Findings: `docs/PHASE0_FINDINGS.md`.

## Phase 1: ingest
`python -m ranker.ingest [--week N]` resolves season/week, fetches 9 calls into
`data/raw/{season}-w{week}/{ts}/`, and writes `normalized_players.csv` + `normalized_meta.json` there.
`--from-snapshot DIR` rebuilds offline from a saved snapshot. Tests: `python -m pytest`.

Approved Phase 0 decisions, as implemented (values in `ranker/priors.yaml`):
- Tiers derived from ECR spread (`ranker/tiers.py`, k=1.5).
- Field ADP will merge positional ECR by projected points (Phase 4).
- Fumbles lost = fumbles x 0.5.
- OUT/IR/PUP/Suspended/Doubtful override the API probability of playing; Questionable/none use the API value, else default.
- ECR players without a projection are dropped; projected players without ECR are kept only at or above
  max(1.0, the position's lowest projection among ECR-ranked players), with ranks imputed after the last ranked player.

## Phase 2: contests, scoring, slot solver
- `contests/dk_battle_royale.yaml` (primary target; see `docs/BATTLE_ROYALE_FORMAT.md`) and `contests/nfl_snake_showdown.yaml`:
  every value is marked `VERIFY_FROM_CONTEST_PAGE`.
  Set `verified: true` after checking; until then builds carry a warning.
- `contests/scoring/dk_nfl.yaml`: DK scoring (linear terms, yardage bonuses, DST points-allowed brackets).
- `ranker/scoring.py`: linear rescoring of FP stat lines. Bonuses apply only to simulated yardage. DST points allowed
  use an expected bracket score under Normal(def_pa, 9.5).
- `ranker/lineup.py`: vectorized slot solver (greedy, exact for nested eligibility; scipy assignment fallback), best-ball or fixed lineups.
- `ranker/contest.py`: config validation, roster feasibility (`can_add`) via bipartite matching, and the 2-team rule.
- `ranker/slate.py`: slates (`main`, `sunday`, `full`, `game`) built from kickoff times.
- `python -m scripts.phase2_report <snapshot>` prints a sanity report.

## Phase 3: simulation
`python -m ranker.sim <snapshot> [--slate main]` prints the sanity report (sample: `docs/PHASE3_SANITY_2026w14.txt`).
- `ranker/correlation.py`: depth roles from within-team ECR order, prior matrix, nearest-correlation repair (Higham 2002).
- `ranker/sim.py`: CV = position prior x ECR-spread scale. Zero-inflated lognormal (miss = 1 - p_play) through a Gaussian copula,
  built per game block. Yardage bonuses apply to simulated yardage (projected yards x outcome / mean).
  Seeded per season/week/contest/slate.

## Phase 4: ranking and export
`python -m ranker.build [--from-snapshot DIR] [--slate main]` builds and publishes every slate of the contest to `out/`.
- `ranker/field.py`: field ADP (positional ECR order, merged across positions by simulated mean over replacement).
  Simulated pods with legal rosters and a scarcity guard. Per-sim top-1% leaderboard threshold.
- `ranker/rank.py`:
  - `value_rank`: the spec's score. Win-probability gain from swapping the player into typical field rosters, plus leverage.
  - `pre_rank`: the list to enter in DK, a simulated draft order from every slot that defers players the field leaves available.
- `ranker/export.py`: `meta.json`, `players.json` (pre_rank order = sims column order), `sims.bin` / `thresholds.bin`
  (int16 LE, x10, row-major), `out/index.json`. Writes are atomic. Rank changes come from the previous build.
- Locked slates (first kickoff passed) are not rebuilt. On API failure, published slates are marked stale.

## Phase 5: frontend

Static files in `web/` (no build step). Data is read from `data/` relative to the page (override with `window.DK_DATA_BASE`); nginx maps `/data/` to `out/`.

Local preview: `python -m scripts.dev_server --port 8000`, then open `http://127.0.0.1:8000/`.

- **Pre-rank:** ordered by `pre_rank`; position chips; "Copy list" copies the list as text for entering into DK by hand. Each row shows the injury badge (with P(play) when below 98%), ECR rank/tier, field ADP, and the rank change since the previous build (up/down arrows, `new`).
- **Live draft:** tap a row, then tap Mine or Taken. Undo reverts the last tap; Reset clears the draft. State is stored per slate in localStorage under `dkr:<slate dir>`.
  - The headline number is the P(top 1%) of the roster you'd end up with: your players + this player + for each of your later picks, the best pre-ranked player the field is expected to leave (`field_adp` > that pick), checked against the per-sim thresholds.
  - The second number is the difference against taking the top pre-ranked legal player now. `+0.0` means taking this player now ends in the same roster as waiting, because the model expects him to still be there later.
  - Only the top 40 legal players by pre_rank, plus search hits, are scored; the rest are listed greyed with their pre_rank. "no slot" means adding the player would make the roster illegal.
  - `avail N%` = P(player still available at your next pick; if you are on the clock, at your following pick). It comes from 300 noisy-ADP drafts and ignores opponents' roster needs.
  - `STK` marks a QB teammate. `BB` marks a bring-back: a player on the opponent of a QB you've already stacked.
- **Measured (Chromium, 390x844):**
  - Main slate (248 players x 5000 sims): sims load in 0.5-0.7 s from localhost.
  - Tap-to-render takes 56-187 ms with the CPU throttled 4x and about 6-40 ms unthrottled.
