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
- `ranker/sim.py`: CV = position prior x scale. RB/WR/TE: scale = 1 + 0.5 x (ECR rank spread / neighbours' spread - 1), clamped to 0.85-1.25 (expert disagreement is weak evidence of volatility). QB: scale = 1 + 1.5 x (rushing share of projected points - median QB share), same clamp (rushing is a QB's extra upside). Zero-inflated lognormal (miss = 1 - p_play) through a Gaussian copula,
  built per game block. Yardage bonuses apply to simulated yardage (projected yards x outcome / mean).
  Seeded per season/week/contest/slate.

## Projections: FantasyPros + betting markets + ECR
- `ranker/bp_client.py`: BettingPros API v3 (`BP_API_KEY` in `.env`, sent as `x-api-key`, never to the frontend). Each live ingest pulls the week's events and every offer for passing yards/TDs/INTs/completions/attempts, rushing yards/attempts, receiving yards, receptions, anytime TD, plus game total/spread/moneyline (~80 calls, ~90 s). Offers carry FantasyPros player ids. Saved to the snapshot as `bp_events.json` / `bp_offers.json`. A failed or missing key only adds a warning: the build runs on FantasyPros alone.
- `ranker/market.py`: de-vigged over/under probability -> market mean per stat (Poisson for TDs, INTs, receptions; line + z x cv x line for yardage and attempts; anytime TD -> expected TDs = -ln(1 - p), split rush/rec by FP's split). Each stat is scaled to FP's level (median FP / market ratio) so the market moves players relative to each other. Blended stat = 0.4 FP + 0.6 market (`market.weight`). Uncovered players keep FP.
- The DK mean is then pulled toward the mean the player's positional ECR rank implies (the k-th best projection for the player ranked k-th): `projection.ecr_blend` 0.25 with props, `ecr_blend_no_market` 0.4 without. Projected yardage is scaled with it so bonuses stay consistent.

## BettingPros call budget
The BettingPros key allows 100 calls a day. One full fetch takes about 35 calls: 1 for events, then pages of 20 offers for passing (5), rushing/receiving (24), anytime TD (1) and game lines (3).
- **Only markets that score.** Completions, pass attempts and rush attempts score no DK points and are not fetched.
- **Only open games.** Games already started or final are left out of the offer requests.
- **Reuse.** If this week's last fetched lines are under 90 minutes old (`market.bp_min_refresh_min`), the build copies them into the new snapshot instead of fetching.
- **Budget.** Every HTTP attempt is logged to `data/bp_calls.json`. A fetch starts only if the rolling 24-hour count leaves room for a full fetch, sized by the last fetch's call count, with 5 calls held back (`bp_daily_limit`, `bp_reserve`). A fetch that hits the limit or fails part-way stops, and the build reuses the last fetched lines. A 429 is not retried.
- **Visibility.** The build warns when the lines it used are over 12 h old. The rebuild bar shows calls used in the last 24 h.
- **Playoff futures.** 4 calls per fetch, at most once per 12 h.
- **Schedule cost.** The five scheduled builds cost about 35 calls each. Sunday's two builds use about 70, which leaves room for one manual rebuild with fresh lines; later ones reuse lines.

## DraftKings ADP (optional, recommended)
DK's contest page offers a pre-draft rankings CSV (ID, Name, Position, ADP, Team). Download it and press **Upload DK ADP** on the site's Info tab. The upload is saved for the slate shown (`data/adp/<slate>.csv`, via `POST /api/adp?slate=...`). Then press **Rebuild now**.
- **Field model.** The simulated field drafts from DK's ADP. Players without an ADP come after every player with one, in model order. This replaces the ECR-based model ADP, which put Higgins at 63 (DK: 28) and Corum at 15 (DK: 32). The projection-order field model drops to half weight.
- **Upload file.** **Download DK rankings CSV** on the Info tab writes DK's own file with its rows in the order of the list on screen, so it follows the ranking settings selected. The players the list ranks come first, in list order, then DK's other rows in DK's order. The build publishes `dk_template.json` for this: DK's rows with the matched player id each. It also publishes `dk_rankings.csv`, the same file for the default list. Upload the file to DK yourself. Nothing in this project contacts DraftKings.
- **Matching.** Players are matched by name and position, then by last name, team and position. The build ignores a file, with a warning, if it was uploaded more than 6.5 days before the slate locks or if under 80% of its ranked players match the slate.

## Ranking settings
The Info tab has a **Ranking settings** panel. Changes apply instantly, to every slate, and are kept in the browser. Nothing is sent to the server.

| Setting | Options | Effect |
|---|---|---|
| Optimize for | top 1% (default), 5%, 20%, 50% | The finish the list optimizer targets. Top 1% rewards ceiling most. Top 50% is close to ranking by projection. The live tab's cutoff stays at the contest's top 1%. |
| Volatility (expert disagreement) | off, half (default), full | How much a RB/WR/TE's ECR rank spread widens his range: shrink 0 / 0.5 / 1.0, clamp [0.85, 1.25] or [0.75, 1.5] for full. QB volatility from rushing share applies in all three. |
| Injuries | FantasyPros (default), status only | Questionable players: FP's play probability, or a fixed 0.75. |

**How the switch is instant.** `ranker.build` publishes the default combination. Then `ranker.schedule` starts `ranker.variants` in the background, which optimizes the other 23 combinations for every unlocked slate. It uses the build's snapshot (no API calls), field ADP and sim seed, so a list differs from the default only through the setting.
- **Output, per slate:**
  - `variants/<ceiling>.<volatility>.<injuries>.json`: rank, autopick share, projections and play probability per player.
  - for volatility and injury choices: `variants/sims-*.bin` and `thr-*.bin`, so the Live draft tab follows them.
  - `variants.json`: what is ready.
- **Timing.** Lists appear one by one, most likely-used first. Each list gets `autopick.variant_time_budget_s` (120 s) and starts from the previous build's list for the same combination. The run uses one worker per core minus one, at low priority.
- **Not ready yet.** If a combination isn't ready, the page shows the default list with a note saying whether the lists are computing, were never computed for this build (a build made before this feature, or the run was stopped), or failed (the error is kept in `variants.json`). The page checks again every 30 s. **Compute now** (`POST /api/variants`) starts `ranker.variants` for the current build without a rebuild or any API call, unless it or a build is already running.
- **New builds.** A new build stops a running `ranker.variants` and starts it again for the new build.

## Phase 4: pre-rank (autopick list) and export
`python -m ranker.build [--from-snapshot DIR] [--slate main]` builds and publishes every slate of the contest to `out/`.

The pre-rank is a guide for live drafting: take the highest-ranked available player. It is optimized as exactly that, a list drafted top-down (the same rule DK autopick uses: highest-listed legal player).
**No stacking in the pre-rank.** A static list can't condition on the roster you've built, so it is optimized on sims with correlation switched off (`autopick.correlated: false`): each player keeps his own distribution and ceiling, teammates no longer move together. The published `sims.bin` stays correlated, so the Live draft tab still credits a stack once you hold a teammate.

- `ranker/autopick.py`
  - **Draft engine.** Snake draft with fixed field boards. Field drafters take the first legal player on their board: slots, caps, the 2-team rule, and no starving the pod of a position. My drafter takes the highest-listed legal player.
  - **Field ensemble.** No Battle Royale ADP exists, so the list is scored against several field models at once (`autopick.fields`, equal weight):
    - the ECR-based field ADP with loose board noise (sd 2 + 0.25 x rank);
    - the projection-value order with the same noise;
    - the ECR ADP with tight noise (1 + 0.1 x rank).

    Each model gets its own per-sim top-1% cutoff from 600 simulated pods.
  - **Objective.** The mean over models, draft slots and pre-drawn drafts of the roster's P(top 1%). Each sim counts Phi((score - T) / 5), so near-misses carry information.
  - **Search.**
    - Starting point: the best of three baselines (ECR order, projection-value order, last published list).
    - Moves: single-player insertion moves of 1 to 21 spots.
    - Speed: all drafts are pre-drawn (common random numbers). The engine records what was available at each of my picks, so a move re-runs only the drafts whose choices it changes.
    - Acceptance: a move is kept when its paired gain clears 2 standard errors.
    - Settle step: players are then moved toward field-ADP order wherever that changes no simulated draft. The order among players the list never chooses between is arbitrary, so they are shown in the order people expect.
  - **Held-out check.** The final list and the baselines are scored on fresh drafts and the other half of the sims. If the optimized list does not beat the best baseline there, the baseline is published, with a warning. On a rebuild, the last published list is kept unless the new one beats it on the held-out drafts by at least `min_z` standard errors (paired), so lists don't churn on noise.
  - **Scorecard (`meta.json` -> `scorecard`).** For each candidate list:
    - held-out P(top 1%), overall and per field model;
    - mean roster points;
    - roster composition (QB/RB/WR/TE counts).

    Also the biggest list-vs-ADP deviations among players the list drafts. `players.json` carries `my_share` and `my_median_pick` (how often and where the list drafts each player on autopick), `field_drafted`, `proj_rank` and `market_stats`.
- `ranker/field.py`: field ADP (positional ECR order, merged across positions by simulated mean over replacement; replacement = first player a full pod leaves undrafted, counting FLEX and bench), batched best-ball roster scoring.
- `python -m scripts.stability SNAPSHOT --slate main --seeds 3 --top 40`: rebuilds one slate under several seeds and reports rank correlation of the top N and the players who move most.
- `ranker/export.py`: `meta.json`, `players.json` (pre_rank order = sims column order), `sims.bin` / `thresholds.bin`
  (int16 LE, x10, row-major; thresholds = mean of the field models' per-sim cutoffs), `out/index.json`. Writes are atomic. Rank changes come from the previous build.
- Locked slates (first kickoff passed) are not rebuilt. On API failure, published slates are marked stale.
- Sims: 10,000 per slate for the optimizer (`sim.n_sims`); the first 5,000 are published to `sims.bin` (`sim.n_publish`).
- Build time: about 3 min per slate, plus ~90 s for the BettingPros pull.

## Tiers
The pre-rank shows tier lines: overall in the ALL view, and by position in the position views. Each row also carries "WR T2", the player's tier among his position.
- **Value per player.** For each player the list can reach, take the simulated field rosters that hold him (up to 200 per field model, 2,000 sims). Compare each roster's chance of reaching the target finish with the same roster with his position's replacement-level player in his place, then average. This value accounts for ceiling (through the selected target) and position (through replacement level), and follows the ranking settings.
- **Tiers.** The list is split into contiguous groups of similar value by an exact dynamic program. It minimizes within-tier squared error plus a cost per tier of `autopick.tiers.kappa` (0.4) x the variance of the values. Position tiers use the same split on each position's players in list order. Players past the list's reach (the deepest pick it makes in simulated drafts) form one last tier.
- **Tiers follow the list.** A tier is a run of consecutive list spots, so a later tier can hold a player with a higher value than one in an earlier tier when the list places him later (usually because the field takes him later).
- **Fields.** `players.json` carries `tier`, `pos_tier` and `value` (in percentage points of hit rate). Variant lists carry `tier` and `pos_tier`. The cost is about 10 s per list.

## Phase 5: frontend
Three tabs. **Pre-rank** shows only the list, the Rebuild button and "Updated X ago"; red banners appear only for a locked slate or stale data. **Live draft** is the draft board. **Info** holds everything else: build and lock times, rebuild and BettingPros status, the draft-test scorecard, build warnings, DK ADP upload and download, ranking settings, and how to read the list.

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

## Playoff Best Ball
DK NFL Playoff Best Ball is published as its own slate (`playoffs`) next to the Battle Royale slates. The rules are in `contests/dk_playoff_best_ball.yaml` (from DK's rules page): 12 picks in 6-player pods; QB, RB, WR, WR, TE, FLEX plus 6 bench; at most 3 QB and 3 TE; 2 NFL teams minimum; full PPR. The tournament has 4 rounds (Wild Card, Divisional, Conference, Super Bowl). Each round is scored on its own, and a set number of entries per contest advance.

**Runs with the regular build.** `ranker.build` (default contest, no `--slate`) runs `ranker.playoffs` after the Battle Royale slates on the same ingest. A playoff failure logs an error and leaves the BR slates published. `--no-playoffs` skips it. Standalone: `python -m ranker.playoffs [--from-snapshot DIR] [--tournament millionaire] [--allow-locked]`. The slate builds from `playoffs.start_utc` until `playoffs.lock_utc` (the first Wild Card kickoff) in the contest file.

**One build.** The playoff list lives in `out/{season}-dk_playoff_best_ball-playoffs/` and is rebuilt in place every week; older per-week directories are removed on the next build.

**Team futures.** `ranker/futures.py` pulls BettingPros team futures: Super Bowl, conference, division and make-playoffs markets (4 calls). The result is saved to `data/futures/<UTC>.json` and reused for 12 h (`playoffs.futures_refresh_h`), or when the daily budget is short, or when a fetch fails. Each market is de-vigged by the power method (fair p = implied^k, k solving sum = 1), which takes more of the book's margin from long shots than dividing by the sum does: SF's NFC odds 40.4% -> 43.7%. The markets are made consistent: P(make) >= P(division), P(make) >= P(conference), and 3 wild cards per conference.
- **Mid-game pulls.** Books suspend or drop futures while games are on. No fetch runs from 15 min before a kickoff of the week until 4 h after it. A pull is rejected (saved marked `rejected`, the last good pull used, a build warning shown) when a conference has more than 7 teams certain to make it, or a team that was 50%+ to make it has lost its Super Bowl price. The same problem in a rejected pull 6+ h older is accepted as real. Saved pulls are checked against the pull before them when picked for reuse, so a bad pull saved before this check is skipped too. A team with a conference price and no make-playoffs price is read as clinched only with a non-losing record.
- **Stale prices.** Books leave dead quotes up (Dec 22: NO and ATL, 4-10 with 3 left, priced to win the NFC South; CAR, 8-6, at 21%). `futures.standings_sim` plays out the remaining games from the records alone (win rate shrunk toward .500, ties random). A division whose prices give more than 5% to a team the standings give under 1%, or under 90% to a team they give over 99%, takes the standings' division odds; the same per team for make-playoffs. The team's `source` says so. A clean pull is left alone.

**Bracket** (`ranker/bracket.py`). Each sim draws the 7 seeds per conference from the futures (division winners first, then wild cards by fitted weights) and plays the bracket: 2v7, 3v6, 4v5, with the 1 seed playing the lowest remaining seed. The higher seed is at home, and the Super Bowl is neutral. Team ratings are fitted so the simulated P(win conference) matches the market (max error printed in the build log).
- After Week 18, enter the real seeds under `playoffs.seeds` in the contest file (`{BUF: 1, KC: 2, ...}`, team code -> seed, all 14 teams). The bracket then uses them instead of the futures.

**Player points per round** (`ranker/playoffs.py`). 0 when the team doesn't play that round. Otherwise the player's weekly projection is rescaled by the team's implied points in the simulated game against this week's implied points (clamped to 0.8-1.2). The draw is correlated with the team's offense and passing factors, which are correlated with the game margin: a QB's big game and his team's win go together. A player is unavailable for the whole postseason with a probability set by his current injury designation (`playoffs.miss`).
- **Spread by volume.** The weekly CV is multiplied by (points per game / `cv_ref`[position]) ^ -0.3, clamped to 0.85-1.6: a WR at 7 points gets 1.26x the CV of a WR at 15, because low-volume players' points hang on a few targets and touchdowns.
- **Teammate correlation.** `playoffs.loadings` put QB-WR at 0.32, QB-TE 0.31, QB-RB 0.05, RB-WR 0.01, near `correlation.same_team`. The shared-factor form can't make WR-WR negative (0.16; prior -0.05).

**Objective.** The list maximizes expected return: expected prize / entry fee. For each sim and round, the score needed to advance comes from the simulated field's scores. With `a` of `k` entries advancing, P(advance) = P(at least k - a of k-1 field entries score lower). The final round pays by placement in the final contest. The field drafts from DK's ADP (upload the playoff pre-draft rankings CSV on the slate's Info tab) and stacks teammates: its models give a bonus to a player whose team it already holds within its last 12 picks. A fourth field model (`sb_favorites`) drafts from DK's ADP with Super Bowl favourites moved up: ADP / (1 + `sb_tilt` x (P(team plays the Super Bowl) - mean)); at `sb_tilt` 1, SF players go at 0.78x their ADP and DET players at 1.08x. A deviation from ADP that only pays because the plain-ADP field under-drafts the favourite is worth less against it.
- **Search.** A move is kept only if its gain beats 3.5 standard errors (`min_z`; Battle Royale uses 2): each pass tests about 800 candidate moves, and at 2 SE the list took marginal deviations that depended most on the model being exact. After the search, every player 3+ spots off DK ADP is tried back at his ADP spot, largest deviation first, and goes back unless that loses more than `min_z` standard errors (`revert_to_adp`): a projection-order start brings deviations no move ever tested, some neutral, some wrong (Nix and Cousins 40 spots late cost 0.07x each). The search runs from the two best baselines (ADP order, projection order, last list), `time_budget_s` each, and keeps the better. Players whose team averages under 0.15 playoff games (`demote_games`) go last in every list. Players the list never chooses between are shown in projection value order (`settle_order: value`), not DK ADP: DK's ADP keeps eliminated players in range.
- **Reusing the last list.** A rebuild starts from the last published list and keeps it unless the new list beats it by `keep_previous_z` (2) standard errors on held-out drafts, but only when the last list came from the same model: meta.json carries `model_fp`, a hash of the playoff, autopick and sim settings plus `playoffs.MODEL_VERSION` (bump it with code changes to the model). A list from another model is neither a starting point nor held against the new one.
- **Old projections.** A player without a projection this week gets his latest one from the last 4 weeks only if his team has no game this week (bye) or he carries an injury designation. A healthy player on a team that plays, projected 0, is out of the lineup and stays out. Designations come from the whole injury feed (`normalized_meta.injuries`), so a player the ingest dropped for having no projection this week still counts: Lawrence, OUT (concussion) in week 15, keeps his week-14 projection with a `playoffs.miss` O chance (0.5) of missing the whole postseason.
- **One QB per team.** A team's QBs are ordered by per-game projection; each plays only in sims where every QB above him is out. Ewers, projected as this week's starter, plays only in the sims where Lawrence misses the postseason.
- **Capped prizes while optimizing.** The search and the held-out check use each prize capped at the prize for the top 1% of the final (`playoffs.prize_cap_frac`; $25,000 in the placeholder Millionaire curve). Uncapped, a few simulated $1M-$100k finishes decided the objective: a list scored 3.2x the fee in training and 1.2x on held-out sims, and lost to ADP order. Capped, the optimized list beat ADP order on held-out sims under both measures. The Info tab shows both numbers.
- **Build time.** About 8.5 minutes for the default tournament (4,000 sims, 300 pods per field model, two 150 s searches, up to 120 s for the revert pass, up to 80 s for tiers, computed for at most 96 list spots). The other tournaments and volatility choices are computed by `ranker.variants` afterwards.
- `contests/dk_playoff_best_ball.yaml` -> `tournaments`: entry fee, contest size and advancers per round, final contest size and payouts. **The values shipped are placeholders** (`verified: false`) and carry a warning until replaced with the numbers from DK's contest details. Add any tournament with the same fields; each gets its own list.
- Settings for the playoff slate: **Tournament** and **Volatility**. The other lists are computed by `ranker.variants` like the BR settings.
- The Info tab shows the tournament, the draft test (expected return and P(reach each round) for the list and the field-order baselines) and a teams table (P(make), P(bye), expected games, P(win SB), market vs simulated).
- The Live draft tab is not available for this slate.

## Phase 6: deployment

Step-by-step server guide: `docs/DEPLOY.md`.

Rebuild button: `ranker/trigger.py` (systemd unit `deploy/dk-nfl-ranker-trigger.service`). nginx proxies `/api/status` and `/api/rebuild` to it on 127.0.0.1:8099, and it runs `ranker.schedule --force` with a single-build guard and a 10-minute cooldown. With no backend, as on the dev server, the button is hidden.

`sudo deploy/setup.sh --domain draft.example.com --tls --email you@example.com` on a Debian/Ubuntu VPS.

What it does:
- Installs nginx, python3-venv, cron, logrotate and tzdata (plus certbot with `--tls`).
- Creates the system user `dkr`, rsyncs the code to `/opt/dk-nfl-ranker` and installs the venv.
- Prompts for `FP_API_KEY` (and optional `BP_API_KEY`) and writes them to `APP/.env` (mode 600, owner `dkr`). That file is outside the served directories.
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
