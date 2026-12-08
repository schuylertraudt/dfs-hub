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
