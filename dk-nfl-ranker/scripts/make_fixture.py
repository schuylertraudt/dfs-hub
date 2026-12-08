"""Pack a raw snapshot into a compact test fixture (players directory trimmed
to referenced IDs). python -m scripts.make_fixture <snapshot_dir> <out.json.gz>"""
import gzip, json, sys
from pathlib import Path

snap, out = Path(sys.argv[1]), Path(sys.argv[2])
manifest = json.loads((snap / "manifest.json").read_text())
bodies = {f.stem: json.loads(f.read_text())["body"] for f in snap.glob("*.json")
          if f.name not in ("manifest.json", "normalized_meta.json")}
ids = {p["fpid"] for p in bodies["projections"]["players"]}
ids |= {x["player_id"] for x in bodies["injuries"]["injuries"]}
for k, b in bodies.items():
    if k.startswith("ecr_"):
        ids |= {p["player_id"] for p in b["players"]}
bodies["players"]["players"] = [p for p in bodies["players"]["players"] if p["player_id"] in ids]
fx = {"manifest": {k: manifest[k] for k in ("season", "week", "fetched_utc")}, "bodies": bodies}
out.write_bytes(gzip.compress(json.dumps(fx, separators=(",", ":")).encode()))
print(out, out.stat().st_size, "bytes")
