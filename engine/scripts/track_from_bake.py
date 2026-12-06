import json, sys
B = sys.argv[1]; fr = [json.loads(l) for l in open(f'{B}/frames.jsonl')]; meta = json.load(open(f'{B}/meta.json'))
st = [f.get('st') or {} for f in fr]; t0 = (st[0].get('t', 0) - 1 / 30) if st else 0
json.dump({'fps': 30, 't0': t0, 'states': st, 'events': meta['events']}, open(f'{B}/track.json', 'w')); print('track', len(st), t0)
