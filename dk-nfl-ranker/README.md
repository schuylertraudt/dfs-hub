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

## Projection blend
Points come from FP projections; the field model drafts by FP ECR. Where they disagree, the gap would read as free leverage (the field ignoring a strong player) when it is usually the experts reacting to something the projection hasn't absorbed. Each projection is pulled `projection.ecr_blend` (0.5) of the way toward the mean its positional ECR rank implies: the position's k-th best projection this week, for the player ranked k-th. Projected yardage is scaled by the same ratio so bonuses stay consistent.

## Phase 4: ranking and export
`python -m ranker.build [--from-snapshot DIR] [--slate main]` builds and publishes every slate of the contest to `out/`.
- `ranker/field.py`: field ADP (positional ECR order, merged across positions by simulated mean over replacement; replacement = first player a full pod leaves undrafted, counting FLEX and bench, which go to RB/WR/TE).
  Simulated pods with legal rosters and a scarcity guard. Each drafter's board is ADP + noise whose spread grows with the pick (`field.adp_noise_sd + adp_noise_slope x ADP`): real drafters scatter more late, and a flat spread gave every player past the pod's last pick zero field ownership and full leverage. The slope is an assumption (no DK draft data from FantasyPros); `players.json` carries `field_drafted`, the share of simulated pods that draft each player. Per-sim top-1% leaderboard threshold; P(top 1%) counts each sim as Phi((score - T) / `rank.hit_softness`) rather than 0/1, so near-misses carry information.
- `ranker/rank.py`:
  - `value_rank`: the spec's score. Win-probability gain from swapping the player into 60 field rosters, blended `rank.ownership_weight` (0.5) against the per-sim top-1% cutoff the field sets (ownership/leverage) and the rest against one fixed cutoff (ownership-blind). The field's ownership is modelled from FantasyPros ECR, not observed: no DraftKings Battle Royale draft data is available, so it isn't trusted fully. Gain is averaged over every same-position member he could replace, plus leverage. Leverage applies only to players who add value, ramping in up to 10% of the top gain. A standard error is estimated from the spread across rosters and split-half sims.
  - `pre_rank`: the list to enter in DK, from 240 simulated drafts (40 from each slot).
    - **How my simulated drafter picks:** full-horizon lookahead. For each top candidate it rolls my remaining picks forward, counting the expected best value at each later pick given that opponents draft at their ADP rates. A player the field leaves undrafted is taken late, because he is still there in every rollout; early picks go to players who won't last.
    - **Roster awareness:** a player who could only sit on the bench is valued by the exact change in my roster's P(top 1%) once all starting slots are filled; before that, by a per-position bench weight measured on full field rosters (a backup QB covers one slot, a backup WR three). The rollout only takes positions that still let the remaining picks fill every starting slot.
    - **Value noise:** each simulated pick perturbs the candidates' values by their standard error, so statistically tied players split drafts instead of one taking all of them.
    - **List order:** one continuous key per player, blending two positions by my share of drafts (full weight at 50%):
      - my median pick, for players I draft;
      - otherwise right after the latest-taken of the players I draft (in at least 5% of drafts) whose value is higher. The list is an autopick order: a player never sits above a better player I'd simply take later because he lasts. Past every drafted player, players follow value order. The value is shrunk toward a ceiling prior (90th percentile over positional replacement) in proportion to its noise, so near-zero players are ordered by upside rather than sim noise.
  - `python -m scripts.stability SNAPSHOT --slate main --seeds 5 --top 40`: rebuilds one slate under several seeds and reports the rank-correlation of the top N and the players who move most.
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
- **Measured (Chromium, 390x844), main slate (339 players x 5000 sims):**
  - Sims load in 0.8-0.9 s from localhost; the gzipped `sims.bin` is 1.95 MB.
  - Tap-to-render takes 50-157 ms with the CPU throttled 4x (one outlier at 212 ms in 48 taps).

## Phase 6: deployment

Step-by-step server guide: `docs/DEPLOY.md`.

Rebuild button: `ranker/trigger.py` (systemd unit `deploy/dk-nfl-ranker-trigger.service`). nginx proxies `/api/status` and `/api/rebuild` to it on 127.0.0.1:8099, and it runs `ranker.schedule --force` with a single-build guard and a 10-minute cooldown. With no backend, as on the dev server, the button is hidden.

`sudo deploy/setup.sh --domain draft.example.com --tls --email you@example.com` on a Debian/Ubuntu VPS.

What it does:
- Installs nginx, python3-venv, cron, logrotate and tzdata (plus certbot with `--tls`).
- Creates the system user `dkr`, rsyncs the code to `/opt/dk-nfl-ranker` and installs the venv.
- Prompts for `FP_API_KEY` and writes it to `APP/.env` (mode 600, owner `dkr`). That file is outside the served directories.
- Prompts for the basic-auth password (bcrypt, saved to `/etc/nginx/dk-nfl-ranker.htpasswd`).
- Installs the nginx site from `deploy/nginx.conf`, the crontab and the logrotate config.
- Runs a first build.

Rerunning it deploys a new version. The key, the password, `out/`, `data/` and the certbot TLS edits are kept.

**Schedule (US Eastern):** Wed 18:00, Thu 16:00, Fri 20:00, Sun 09:00, Sun 11:00.
- The schedule lives in `ranker/schedule.py`. Cron only ticks: `*/15 * * * * python -m ranker.schedule`. Each tick builds if a scheduled time passed less than 60 minutes ago and that run hasn't succeeded yet.
- DST and the server's timezone don't matter.
- A failed run is retried on later ticks, up to 4 attempts.
- A slate whose first game has kicked off is not rebuilt.
- Log: `APP/logs/build.log`. To see upcoming runs: `python -m ranker.schedule --next`. To build now: `python -m ranker.schedule --force`.

**Failure handling:**
- **FantasyPros failure** (HTTP errors after retries, validation errors): nothing is rebuilt and the last good builds stay published. Each one gets `stale: true` and a freshness warning, which the page shows as a red banner.
- **Any other build exception:** handled the same way, with the message `build error: ...`.
- **Old builds:** the page shows a warning when an unlocked slate's build is more than 48 h old.

**Retention:** after a successful build, slates that locked more than 10 days ago and raw API snapshots older than 60 days are deleted.

**nginx** (`deploy/nginx.conf`):
- Serves `web/` at `/` and `out/` at `/data/`, with basic auth on every path.
- gzip covers JSON, JS, CSS and `.bin`.
- `Cache-Control: no-cache`, so the browser revalidates against the ETag and gets a 304 when the file is unchanged.
- Denies dotfiles: `.staging-*` build directories and temp files.
- Sets a strict CSP (`'self'` only) plus nosniff, `X-Frame-Options: DENY` and no-referrer headers.
- Without `--tls` the password is sent in clear text.
