"""paired.py A B [A B ...]: r-vs-r paired comparison per seed + pooled, exact McNemar."""
import json, sys
from math import comb
def load(p): return {json.loads(l)['episode']: json.loads(l) for l in open(p + '/episodes.jsonl')}
def close(x, y):
    fx, fy = x['factors'], y['factors']
    pos = all(abs(a - b) < 1e-4 for o in fx['object_position'] for a, b in zip(fx['object_position'][o], fy['object_position'][o]))
    lit = all(abs(a - b) < 1e-2 for a, b in zip(fx['lighting']['rect_light'], fy['lighting']['rect_light']))
    return pos and lit and x['instruction'] == y['instruction']
def mcn(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)
T = [0] * 4
args = sys.argv[1:]
for A, B in zip(args[::2], args[1::2]):
    a, b = load(A), load(B); assert set(a) == set(b) and len(a) == 50, (A, B)
    assert all(close(a[i], b[i]) for i in a), f'starts differ {A} {B}'
    s = lambda e: e['status'] == 'succeeded'
    r = [sum(s(a[i]) and s(b[i]) for i in a), sum(s(a[i]) and not s(b[i]) for i in a),
         sum(s(b[i]) and not s(a[i]) for i in a), sum(not s(a[i]) and not s(b[i]) for i in a)]
    T = [x + y for x, y in zip(T, r)]
    print(f'{B.split("/")[-1]:>14} vs {A.split("/")[-1]:<14} A {r[0]+r[1]}/50  B {r[0]+r[2]}/50  only A {r[1]}  only B {r[2]}  p={mcn(r[1], r[2]):.3g}')
n = 50 * len(args) // 2
print(f'POOLED A {T[0]+T[1]}/{n}  B {T[0]+T[2]}/{n}  only A {T[1]}  only B {T[2]}  both fail {T[3]}  McNemar exact p={mcn(T[1], T[2]):.3g}')
