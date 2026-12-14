"""Extend the 5K weight curve and the 5K ablation row on Lumina from 50 to 100 prompts: plain CFG at w = 4 and w = 8 and
the pyramid-only cell (REG without the super-native weight) on the 50 prompts that scripts/make_reg_5k_extra.py did not
cover, derived from the 5K rows of jobs/reg_5k6k_ext.jsonl (plain w16 and REG on those prompts, same seeds and reference
files). Rows are shuffled with a fixed seed. Output: jobs/reg_5k_ext2.jsonl (150 rows) -> outputs/reg_5k_ext2.
"""
import collections, json, random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ext = [json.loads(l) for l in open(ROOT / "jobs" / "reg_5k6k_ext.jsonl")]
ext = [r for r in ext if r["height"] == 5120]
plain16 = [r for r in ext if r["tags"]["method"] == "cfg"]; reg = [r for r in ext if r["tags"]["method"] != "cfg"]
assert len(plain16) == 50 and len(reg) == 50
out = []
for r in plain16:
    pid = r["tags"]["prompt_id"]
    for w in (4.0, 8.0):
        out.append({**r, "id": f"cfg_5120_w{w:g}_{pid}", "guidance": w, "tags": {**r["tags"], "experiment": "reg_5k_ext2", "cfg": w}})
for r in reg:
    out.append({**r, "id": f"reg_pyr_5120_w4_{r['tags']['prompt_id']}", "anchor": {k: v for k, v in r["anchor"].items() if k != "super_scale"},
                "tags": {**r["tags"], "experiment": "reg_5k_ext2", "method": "anchor_base_pyr"}})
random.Random(0).shuffle(out)
(ROOT / "jobs" / "reg_5k_ext2.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out))
print(len(out), collections.Counter((r["tags"]["method"], r["tags"]["cfg"]) for r in out))
