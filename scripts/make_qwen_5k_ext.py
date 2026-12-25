#!/usr/bin/env python
"""Write jobs/qwen_5k_ext.jsonl: Qwen-Image at 5K on the other 50 prompts (the (prompt, seed) pairs of the Lumina 5K
extension, jobs/reg_5k6k_ext.jsonl), same three cells as jobs/qwen_5k_grid.jsonl (plain CFG w4 and w16, REG w4), so
the Qwen 5K cells reach n = 100. Output dir qwen_5k_ext; 150 rows, ~2 h per image on one 32 GB card.
"""
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SIZE = 5120
pool = {p["id"]: p for p in map(json.loads, open(ROOT / "prompts" / "kill_or_go_200.jsonl"))}
pairs = {}
for r in map(json.loads, open(ROOT / "jobs" / "reg_5k6k_ext.jsonl")):
    if r["height"] == SIZE:
        pairs[r["tags"]["prompt_id"]] = (r["seed"], r["tags"]["prompt_set"])
rows = []
for pid, (seed, pset) in sorted(pairs.items()):
    p = pool[pid]
    common = {"model": "qwen", "prompt": p["prompt"], "height": SIZE, "width": SIZE, "seed": seed, "extrap": "ntk"}
    for k in ("subject", "expected_count", "ref_file"):
        if k in p:
            common[k] = p[k]
    tags = {"experiment": "qwen_5k_ext", "size": SIZE, "prompt_id": pid, "prompt_set": pset}
    for w in (4.0, 16.0):
        rows.append({"id": f"qcfg_{SIZE}_w{w:g}_{pid}", **common, "guidance": w, "tags": {**tags, "cfg": w, "method": "cfg"}})
    anchor = {"scale": 4.0, "ratio": SIZE // 1024, "base": True, "super_scale": 12.0, "levels": [2]}
    rows.append({"id": f"qreg_{SIZE}_w4_{pid}", **common, "guidance": 4.0, "anchor": anchor,
                 "tags": {**tags, "cfg": 4.0, "method": "reg"}})
random.Random(0).shuffle(rows)
out = ROOT / "jobs" / "qwen_5k_ext.jsonl"
out.write_text("".join(json.dumps(r) + "\n" for r in rows))
print(len(rows), "rows ->", out)
