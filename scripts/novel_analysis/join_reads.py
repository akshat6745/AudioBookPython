"""join_reads.py PREFIX FIRST LAST CHUNK: the first read's pieces as one file (called by run.sh)."""
import glob
import json
import sys

R,F,L,C=sys.argv[1],*map(int,sys.argv[2:]); recs,calls={},[]
for f in glob.glob(f'{R}.c[0-9]*.jsonl'):
    if 'replies' in f: continue
    x=int(f.split('.c')[-1].split('.')[0])
    recs.update({r['chapter']:r for r in map(json.loads,open(f,encoding='utf-8')) if x<=r['chapter']<x+C and F<=r['chapter']<=L})
for f in glob.glob(f'{R}.c[0-9]*.calls.json'): calls+=json.load(open(f))
gone=[c for c in range(F,L+1) if c not in recs]
if gone: sys.exit(f'FAILED: chapters not read: {gone}')
open(f'{R}.jsonl','w',encoding='utf-8').writelines(json.dumps(recs[c],ensure_ascii=False)+'\n' for c in sorted(recs))
json.dump(calls,open(f'{R}.calls.json','w'))
