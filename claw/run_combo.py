#!/usr/bin/env python3
"""combo.py (夹 + 拉回, 12-05 斜角托盘) 批量: 一组爪子参数, N 盘, 几个识别误差。

  python3 run_combo.py --name x --trays 48 --sense 0 2 --L 42 [--arc-r 52.8 | --S 2] [--hook-f 2 --hook-b 2 --lip-side 1]
                       [--exits 抬 拉 挪] [--entries 上 前] [--drags 顺 横] [--phis -45 45] [--offset 15] [--gopen 52.6]
                       [--tray slope_h=6 ramp_len=16]
结果一行一个 (参数, 误差) 写到 --out (jsonl), 带每盘送对几块 (同一批盘子, 好配对比较)。
"""
import argparse
import json
import multiprocessing as mp
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import combo as cb  # noqa: E402
import scoop as sc  # noqa: E402

D = None


def _one(job):
    k, blocks, sigma = job
    why = Counter()
    r = cb.simulate(D, blocks, sigma=sigma, seed=1000 + k, why=why)
    r["why"] = dict(why)
    return r


def main():
    global D
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--data", default=str(HERE.parent / "data" / "identity"))
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--trays", type=int, default=48)
    ap.add_argument("--sense", type=float, nargs="+", default=[2.0])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--L", type=float)
    ap.add_argument("--T", type=float)
    ap.add_argument("--S", type=float)
    ap.add_argument("--arc-r", type=float)
    ap.add_argument("--hook-f", type=float)
    ap.add_argument("--hook-b", type=float)
    ap.add_argument("--lip-t", type=float)
    ap.add_argument("--lip-side", type=int)
    ap.add_argument("--tip", type=float)
    ap.add_argument("--offset", type=float)
    ap.add_argument("--gopen", type=float)
    ap.add_argument("--elbow", type=float)
    ap.add_argument("--elbow-h", type=float)
    ap.add_argument("--lean", type=int, help="1 = 爪臂按 STEP 真实外倾 (step_lean.json)")
    ap.add_argument("--lean-scale", type=float)
    ap.add_argument("--lean-flat", type=float)
    ap.add_argument("--mu-pad", type=float)
    ap.add_argument("--exits", nargs="+")
    ap.add_argument("--entries", nargs="+")
    ap.add_argument("--drags", nargs="+")
    ap.add_argument("--phis", type=float, nargs="+")
    ap.add_argument("--tray", nargs="*", default=[], help="corner_design 参数 key=value, 例 slope_h=8 ramp_len=20")
    ap.add_argument("--out", default=str(HERE.parent / "results" / "combo.jsonl"))
    a = ap.parse_args()
    mp.set_start_method("fork", force=True)
    cb.configure(L=a.L, T=a.T, S=a.S, ARC_R=a.arc_r, HOOK_F=a.hook_f, HOOK_B=a.hook_b, LIP_T=a.lip_t, LIP_SIDE=a.lip_side,
                 TIP=a.tip, OFF=a.offset, G_OPEN=a.gopen, ELBOW=a.elbow, ELBOW_H=a.elbow_h, LEAN=a.lean, LEAN_SCALE=a.lean_scale, LEAN_FLAT=a.lean_flat, MU_PAD=a.mu_pad, EXITS=a.exits,
                 ENTRIES=a.entries, DRAGS=a.drags, PHIS=a.phis)
    over = {}
    for kv in a.tray:
        k, v = kv.split("=", 1)
        if k == "preset":
            over[k] = v
        elif k in ("strict", "dyn350"):
            over[k] = int(v)
        else:
            over[k] = float(v)
    D = cb.corner_design(**over)
    lib = sc.library(sc.load_rounds(a.data))
    rng = np.random.default_rng(a.seed)
    trays = []
    attempts = 0
    max_attempts = max(a.trays * 15, 200)
    while len(trays) < a.trays and attempts < max_attempts:
        attempts += 1
        b = cb.corner_scene(D, lib, a.n, rng)
        if b is not None:
            trays.append(b)
    pack_rate = len(trays) / max(attempts, 1)
    if not trays:
        row = {"name": a.name, "sigma": a.sense[0], "trays": 0, "n": a.n, "correct": 0.0,
               "score": 0.0, "t": 0.0, "wrong": 0, "pack_rate": 0.0, "pack_attempts": attempts,
               "stats": {}, "per_tray": [], "why": {"pack_fail": attempts}, "params": {}, "tray": over, "wall_s": 0.0}
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print("RESULT", a.name, "PACK_FAIL", attempts, flush=True)
        return
    params = {k: getattr(cb.P, k) for k in vars(cb.P) if not k.startswith("_")}
    params = {k: (list(v) if isinstance(v, tuple) else v) for k, v in params.items()}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    for sigma in a.sense:
        t0 = time.time()
        with mp.Pool(a.workers) as pool:
            res = pool.map(_one, [(k, b, sigma) for k, b in enumerate(trays)], chunksize=1)
        N, n = len(res), a.n
        tot = Counter()
        why = Counter()
        for r in res:
            tot.update({k: v for k, v in r.items() if isinstance(v, (int, float))})
            why.update(r["why"])
        row = {"name": a.name, "sigma": sigma, "trays": N, "n": n, "correct": tot["correct"] / (N * n),
               "score": tot["score"] / N, "t": tot["t"] / N, "wrong": tot["wrong_blocks"],
               "pack_rate": round(pack_rate, 3), "pack_attempts": attempts,
               "stats": {k: v for k, v in tot.items() if k not in ("correct", "score", "t", "wrong_blocks")},
               "per_tray": [r["correct"] for r in res], "why": dict(why.most_common(25)),
               "params": params, "tray": over, "wall_s": round(time.time() - t0, 1)}
        with open(a.out, "a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print("RESULT", a.name, sigma, f"{row['correct']:.3f}", f"pack={pack_rate:.2f}", row["stats"], flush=True)


if __name__ == "__main__":
    main()
