#!/usr/bin/env python3
"""用 claw_sim (兜夹物理仿真, 本地副本) 评估爪子尺寸和托盘坡。数据在 ../../vision/exp/identity。

  python3 run_claw.py --name base --trays 24 --sense 0 2 [--L 50 --T 3 --gopen 58 --tip 8 --hook 3 --band 1 --offset 25]
                      [--tray slope_h=11 crest=97 ...]
结果追加到 results/claw.jsonl, 每个 (参数, 误差) 一行。
"""
import argparse
import json
import multiprocessing as mp
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import claw_sim as cs  # noqa: E402
import scoop as sc  # noqa: E402
import scoop_sim as ss  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--data", default=str(HERE.parent / "data" / "identity"))
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--uniform", type=float, default=21.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--trays", type=int, default=24)
    ap.add_argument("--sense", type=float, nargs="+", default=[0.0])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--L", type=float)
    ap.add_argument("--T", type=float)
    ap.add_argument("--gopen", type=float)
    ap.add_argument("--tip", type=float)
    ap.add_argument("--hook", type=float, default=cs.HOOK)
    ap.add_argument("--offset", type=float, default=cs.OFF)
    ap.add_argument("--band", type=int, default=1)
    ap.add_argument("--modes", nargs="+", default=list(cs.MODES))
    ap.add_argument("--reloc-budget", type=int, default=cs.RELOC_BUDGET)
    ap.add_argument("--tray", nargs="*", default=[], help="Design 字段 key=value, 例 slope_h=8")
    ap.add_argument("--out", default=str(HERE.parent / "results" / "claw.jsonl"))
    a = ap.parse_args()
    mp.set_start_method("fork", force=True)
    if a.L is not None:
        cs.L = a.L
    if a.T is not None:
        cs.T = a.T
    if a.gopen is not None:
        cs.G_OPEN = a.gopen
    if a.tip is not None:
        cs.TIP = a.tip
    cs.BAND = bool(a.band)
    cs.HOOK, cs.OFF, cs.MODES, cs.RELOC_BUDGET = a.hook, a.offset, tuple(a.modes), a.reloc_budget
    cs.VERIFY = True
    lib = ss.uniform_library(sc.library(sc.load_rounds(a.data)), a.uniform) if a.uniform else sc.library(sc.load_rounds(a.data))
    d = replace(sc.Design(r_in=a.uniform + 3 if a.uniform else 32.0), servo=cs.SERVO)
    over = {}
    for kv in a.tray:
        k, v = kv.split("=")
        over[k] = float(v)
    if over:
        d = replace(d, **over)
    rng = np.random.default_rng(a.seed)
    trays = []
    for _ in range(a.trays * 3):
        b = sc.random_scene(d, lib, a.n, 0, rng, False)
        if b is not None:
            trays.append(b)
        if len(trays) >= a.trays:
            break
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    for sigma in a.sense:
        t0 = time.time()
        res = cs.batch("claw", d, trays, sigma, a.workers)
        N, n = len(res), a.n
        tot = lambda k: sum(r[k] for r in res)  # noqa: E731
        row = {"name": a.name, "sigma": sigma, "trays": N, "n": n, "correct": tot("correct") / (N * n),
               "score": tot("score") / N, "t": tot("t") / N, "stalls": tot("stalls"), "dumped": tot("dumped"),
               "accidents": tot("accidents"), "look_aborts": tot("look_aborts"), "landing_fail": tot("landing_fail"),
               "params": {"L": cs.L, "T": cs.T, "gopen": cs.G_OPEN, "tip": cs.TIP, "hook": cs.HOOK, "offset": cs.OFF,
                          "band": cs.BAND, "modes": list(cs.MODES), "tray": over},
               "wall_s": round(time.time() - t0, 1)}
        with open(a.out, "a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print("RESULT", json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
