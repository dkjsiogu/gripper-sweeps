"""第 7 轮 (combo) 结果汇总: 送对 %, 夹/拉各几块, 和基准配对比较 (同一批盘子)"""
import glob
import json
import math
import sys

root = sys.argv[1] if len(sys.argv) > 1 else "results7"
base = sys.argv[2] if len(sys.argv) > 2 else "c7_flat_L38"
rows = {}
for f in [x for r_ in root.split(",") for x in glob.glob(f"{r_}/res-*/*.jsonl")]:
    for line in open(f):
        r = json.loads(line)
        rows[(r["name"], r["sigma"])] = r
only = sys.argv[3] if len(sys.argv) > 3 else ""


def paired(a, b):
    d = [x - y for x, y in zip(a, b)]
    n = len(d)
    m = sum(d) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in d) / max(n - 1, 1))
    return m, sd / math.sqrt(n)


for (name, sig), r in sorted(rows.items()):
    if only and only not in name:
        continue
    st = r["stats"]
    N = r["trays"] * r["n"]
    b = rows.get((base, sig))
    cmp = ""
    if b and b is not r:
        m, se = paired(r["per_tray"], b["per_tray"])
        cmp = f"  vs {base}: {m / r['n'] * 100:+5.1f} ± {se / r['n'] * 100:4.1f} 点"
    print(f"{name:22s} σ{sig:g} 送对 {r['correct'] * 100:5.1f}%  夹 {st.get('ok_抬', 0) / N * 100:4.1f}% (上 {st.get('ok_进_上', 0)} 前 {st.get('ok_进_前', 0)})"
          f"  拉 {st.get('ok_拉', 0) / N * 100:4.1f}%  错 {r['wrong']}  {r['t']:.0f}s{cmp}")
