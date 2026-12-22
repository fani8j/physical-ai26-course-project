import sys
s=open("my_tools/merge_r4.py").read();exec(s[s.index("import glob"):s.index("import inspect")]+'R=Path("datasets/fanii1")\n'+s[s.index("WANT ="):s.index("rng =")])
from collections import Counter
c=Counter(g[2] for g in good);print(dict(c),WANT);sys.exit(0 if all(c[k]>=v for k,v in WANT.items()) else 1)
