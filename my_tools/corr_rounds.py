"""corr_rounds.py <snapshots(,...)>: print the number of correction rounds generate_corrections.py will plan for these snapshots
with 6 envs and the env settings it reads (CORR_ONLY, CORR_MIN_GAP, CORR_CROWDED, CORR_SPREAD); the plan itself goes to stderr."""
import os, sys
dirs = sys.argv[1]
src = open("my_tools/generate_corrections.py").read().split("_HOOK = ")[0].replace("_SRC = _RP(__file__)", "_SRC = _RP('my_tools/x.py')")
sys.argv = ["x", "--num_envs", "6"]; os.environ["CORR_SNAPSHOTS"] = dirs
so = sys.stdout; sys.stdout = sys.stderr
exec(src)
sys.stdout = so
print(len(_CORR_PLAN))
