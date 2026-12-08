# Phase 0: FantasyPros API v2 verification

Run: 2026-12-08 02:22 UTC (Mon night ET, during week 13 MNF). Season 2026, target week 14.
Script: `python -m scripts.phase0_verify` → `data/raw/phase0_<ts>/` (one JSON per call, with URL, params,
headers and body) + `findings.json`. 44 calls, all 200 except 5 deliberate invalid-position probes (400).

## Endpoint parameters that work

| Endpoint | Working call | Notes |
|---|---|---|
| Weekly projections | `GET /nfl/{season}/projections?position=ALL&week=N` | One call returns QB,RB,WR,TE,K,DST (422 rows wk14). Per-position also works (`position=QB` etc.). |
| Weekly ECR | `GET /nfl/{season}/consensus-rankings?position=P&week=N&type=weekly&scoring=PPR` | P in QB,RB,WR,TE,K,DST. `week` alone or `type=weekly` alone also gives weekly. Neither → season **Draft** ranking (week "0"). |
| Injuries | `GET /nfl/injuries?week=N` | `week` filters the report. Without it the API-current week's report comes back (week 13: 450 rows; week 14: 281). `season` is ignored. |
| Players | `GET /nfl/players` | 8,581 rows incl. IDP/retired/FA. No params needed. |

## Answers to the Phase 0 questions

1. **Weekly projections/ECR params:** above. `position` is case-sensitive (`qb` → 0 rows).
2. **FLEX/overall ranking:** `position=FLEX` → 400. Valid list returned by the API:
   `QB, RB, WR, TE, K, OP, FLX, DST, IDP, …`.
   - `ALL` (echoes as `FLX`): RB/WR/TE only, 244 rows. **No QB, no DST.**
   - `OP`: QB/RB/WR/TE, 301 rows. It is a **superflex** ranking: QBs occupy ranks 2,3,5,6,8,9,11,12.
   - Neither is a 1-QB overall ranking.
3. **Opponent/game info:** yes, in ECR rows: `player_opponent` ("at GB" / "vs. NYG"), `player_opponent_id`,
   `player_game_kickoff_ts` (unix), `player_game_status`, `player_bye_week`. 30 teams have an opponent in week 14 (2 byes),
   6 distinct kickoff slots. Projections have no opponent; it joins on ID (`fpid` = ECR `player_id`).
4. **Probability of playing:** `probability_of_playing` (string, 0–1).
   With `week=14`: populated for 26/281 rows: all 14 Questionable (0.07–0.95), 2/21 OUT, 10/234 IR. Missing for PUP/Suspended
   and most OUT/IR. Week-14 practice fields (`practice_1..3`) are empty until Wednesday's report.
5. **ECR spread fields:** `rank_ecr` (int), `rank_min` (best, string), `rank_max` (worst, string),
   `rank_ave` (string), `rank_std` (string, e.g. `"0.94"`), `pos_rank` ("QB1"). Fill rate 100% in all positional pulls.
6. **Rate limits:** no rate-limit headers (only `Cache-Control: max-age=180` on projections and `1200` on ECR, served through CloudFront).
   The throttle is API Gateway's: HTTP 429, `X-Amzn-Errortype: TooManyRequestsException`, body `{"message":"Too Many Requests"}`,
   **no `Retry-After`**. Measured: about a 10-request burst, then 1.0 s spacing ran 20/20 clean, 0.75 s → 1/20 429s, 0.5 s → 4–5/20.
   Client now spaces calls 1.1 s and backs off 2/4/8/16 s on 429/5xx. A full build is ~10 calls, well under the limit.

## Conflicts with the spec

1. **No tier field in ECR.** `tier` exists only in the response header, where it means the API subscription level (`"premium"`).
   `players.json` and pre-rank need tiers, so they must be derived (proposal: break where the gap in `rank_ave` between
   neighbours exceeds k × the local `rank_std`).
2. **No usable 1-QB overall ranking.** Field ADP cannot use a FLEX/overall ECR directly. `OP` is superflex and over-drafts QBs.
   `FLX` excludes QB/DST. Options: (a) the spec's fallback, merging positional ECR by projected points; (b) FLX order for
   RB/WR/TE with QB/DST (and K if configured) slotted in by projected points. Record the method in meta either way.
3. **Projections ignore `scoring`.** The header always says `STD`, but every row has `points`, `points_ppr`, `points_half`
   and the full stat line. No impact, since the model re-scores from stats.
4. **Projections silently fall back to RB** for an invalid or missing position (`FLEX`, `OP`, `DEF`, no `position`).
   It returns 200 with RB rows. The normalizer must check the `positions` echo against the request.
5. **The API's "current week" lags.** `players` and no-week ECR report week 13 until the week turns over (after MNF).
   The ranker resolves the target week by kickoff times: if every kickoff of the API week has started, it uses week+1.
   Cron's Wednesday run is unaffected, but week must never be left implicit.
6. **Projection stat names** (for the scoring config):
   - Offense: `pass_att, pass_cmp, pass_yds, pass_tds, pass_ints, rush_att, rush_yds, rush_tds, rec_rec, rec_yds, rec_tds, fumbles, 2pt_tds, ret_tds`.
   - Bonus flags (`pass_yds_300`, `rush_yds_100`, `rec_yds_100`, …) are present but 0 in every row seen, so bonuses come from
     simulated yardage, as the spec already intends.
   - `fumbles` is **fumbles, not fumbles lost**. Lost rate has to be a prior (~0.5) or accepted as is.
   - There is no 2-pt split by pass/rush/rec. `2pt_tds` is a single field.
   - K: `fg, fga, xpt` (no distance split, no misses beyond fga−fg). DST: `def_sack, def_int, def_fr, def_ff, def_td, def_safety, def_pa, def_retd, def_tyda`.
     DK DST scoring needs points-allowed buckets. `def_pa` is a mean only. Moot if the contest excludes K/DST.
7. **Designation values differ from the spec's mapping.** Observed `status`: `Questionable, OUT, IR, PUP, Suspended`
   (`status_short` Q/O/IR/PUP/S). No `Doubtful` this week; it is presumably `D` when present.
   Mapping needed for IR/PUP/Suspended (→ miss 1.0).
   On the week-13 report, 19 `OUT` players carried `probability_of_playing` up to 1.0 (stale model values from before the
   designation). Proposal: a hard status (OUT/IR/PUP/Suspended/Doubtful) overrides the probability; use the probability only for Questionable/none.
8. **ID joins.** Projections use `fpid` and ECR/injuries/players use `player_id`: same ID space.
   All projection, ECR and injury IDs resolve in `/players`.
   For week 14, 23 ECR players have no projection (mostly FBs and deep backups, plus Andy Dalton). They need a dropped-or-zero rule.
   Players with a projection but no ECR (e.g. 25 QBs) need a fallback rank, or must be excluded from the pool.
9. **`rank_std` = 0.00 at the top of positions** (unanimous ranks). The ±10-rank median std-dev can be 0 or tiny, so the CV
   scale needs a floor on the denominator before the [0.75, 1.5] clamp.
10. **Extra fields not in spec, possibly useful:** ECR `r2p_pts` (FP's own projected points), `player_owned_avg`, `start_sit_grade`;
    players `rank_adp_ppr` (season-long ADP, not weekly). The spec allows FP only, and none of these is needed.

## Setup notes
- The key is read from `.env` as `FP_API_KEY`. In this cloud container the proxy injects the header, so runs here use
  `FP_API_KEY=proxy-injected`. On the VPS put the real key in `.env`.
- The repo already held an unrelated multi-sport `dfs-hub` skeleton. This project lives in `dk-nfl-ranker/` alongside it and touches nothing outside.
