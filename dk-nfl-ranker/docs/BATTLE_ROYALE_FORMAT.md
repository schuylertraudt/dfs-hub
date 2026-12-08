# DK NFL Battle Royale: format as configured

Researched 2026-12-08. DraftKings launched the format around week 12 of 2026.
DK's own pages could not be fetched from the build environment, which only allows the FantasyPros API.
Values below come from search-result summaries of third-party explainers and one DK-network article.
Confirm each one on a live contest's details page, then set `verified: true` in `contests/dk_battle_royale.yaml`.

| Rule | Configured value | Source agreement |
|---|---|---|
| Draft | Snake, 7 rounds (42 picks per pod) | Several sources agree |
| Pod size | 6 | Usually 6. "Listed on the contest page", and may be smaller on short slates |
| Roster | QB, RB, WR, WR, TE, FLEX (RB/WR/TE) + 1 bench | One explicit source. Another just says "draft 7 players" |
| Lineup | Best ball: best 6 of 7 count automatically | Most sources agree. One says the bench "does not score", which is ambiguous |
| K / DST | Not included | Not in any roster description |
| Team rule | At least 2 NFL teams | One source. A roster left with one team after a trade is voided |
| Scoring | DK classic: full PPR, +3 at 300 pass / 100 rush / 100 rec yds, 4 pt pass TD, 6 pt rush/rec/return TD, −1 INT and fumble lost | Several sources agree. Matches `contests/scoring/dk_nfl.yaml` |
| Payouts | Contest-wide leaderboard across all pods, no pod prizes, top-heavy (one source: 25% to 1st) | Leaderboard agreed. Split per contest |
| Field size | 600 (placeholder) | One source mentions a 600-entry field |
| Pick clock | 30 s | One source |
| Post-draft | No swaps. A player ruled out scores 0 | Agreed |
| Same player in other pods | Allowed. Each player is unique only within a pod | Agreed |
| Games covered | Two player pools: **Main** (Sunday kickoffs 12:00–16:59 ET) and **Primetime** (the three night games: TNF, SNF, MNF) | Confirmed by user from the DK lobby |

## Consequences for the model
- **Roster legality** (`Contest.feasible` / `can_add`): QB max 2 (start + bench), RB 3, WR 4, TE 3. Every slot must be fillable, so a 7-man roster always holds at least 1 QB and 1 TE. The 2-team rule binds on the last pick.
- **Best ball:** the bench player counts whenever he would beat a starter he is eligible to replace. A bench QB can only replace the QB, never FLEX. The slot solver handles this with no special case.
- **Injuries:** with no swaps, a zero-point outcome is real. `p_play` (zero mass) is applied as is, and OUT/IR players score 0.
- **Leaderboard objective:** target finish = top `target_percentile` (1%) of a `field_size` (600) entry field, from `leaderboard` in the contest config. Both are per contest.
- **Field ADP risk:** opponents on a 30-second clock likely follow DK's default player order (DK's own rankings or projections), which FantasyPros cannot supply. ECR stands in as a proxy. The ADP noise SD (3 picks) absorbs some of the gap.
- **Slates:** `slates: [main, primetime]`. One slate is built per entry, and the frontend lists them.
  Primetime = kickoff 19:00 ET or later, which gives 3 games / 6 teams in week 14. It locks at TNF kickoff, so only builds made before
  Thursday night can serve it. Builds after a slate's lock must not republish it (enforced in Phase 4/6).
  Primetime pools are thin: about 6 teams' players for 6 × 7 = 42 picks, so most draftable starters go.
- **Showdown:** no single-game Battle Royale was found. `nfl_snake_showdown.yaml` stays as an unverified generic config.

## To confirm on a live contest page
Pod size (primetime pods may be smaller), rounds, roster slots, bench scoring (best ball or not), the 2-team rule, entry count, payout table,
whether you can set pre-draft rankings (and whether autodraft uses them), and how DK orders its default player list.
