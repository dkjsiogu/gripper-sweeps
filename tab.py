import json, glob, sys
rows=[]
for f in sorted(glob.glob(sys.argv[1]+'/*/*.jsonl')):
    for l in open(f): rows.append(json.loads(l))
print(f"{'配置':40s} {'σ':>3s} {'送对%':>6s} {'得分':>6s} {'用时s':>6s} 卡死 放弃 被占")
for n in sorted({r['name'] for r in rows}):
    for r in sorted([r for r in rows if r['name']==n], key=lambda r:r['sigma']):
        print(f"{n:40s} {r['sigma']:3.0f} {r['correct']*100:6.1f} {r['score']:6.1f} {r['t']:6.1f} {r['stalls']:3d} {r['look_aborts']:4d} {r['landing_fail']:4d}")
