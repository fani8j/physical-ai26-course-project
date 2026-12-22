"""green_target.py <script.py> [args...]: run a data generator (scripts/datagen/generate.py or one of my_tools/generate_*.py)
with the expert's green-block grasp xy offset replaced by GREEN_GRASP_OFFSET="dx,dy" in metres (default "-0.005,0.0";
the course code has (-0.005, -0.01), which makes the expert close 8.6 mm short of the block centre and miss 4 of 24 green grabs;
0.0 closes 1.0 mm short and grabbed 36 of 36, logs_probe/expert_y0). The course code is not modified: an import hook patches the
module-level dict right after the state-machine module is loaded; every generator reads it at run time."""
import importlib.abc
import importlib.util
import os
import runpy
import sys

OFF = tuple(float(v) for v in os.environ.get("GREEN_GRASP_OFFSET", "-0.005,0.0").split(","))
NAME = "simulator.datagen.state_machine.toy_blocks_collection"


class _Patch(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != NAME:
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(name)
        finally:
            sys.meta_path.insert(0, self)
        run = spec.loader.exec_module

        def exec_module(m):
            run(m)
            old = m._GRASP_XY_OFFSET_PER_OBJECT["green_block"]
            m._GRASP_XY_OFFSET_PER_OBJECT["green_block"] = OFF
            print(f"[green_target] green grasp xy offset {old} -> {OFF}", flush=True)

        spec.loader.exec_module = exec_module
        return spec


sys.meta_path.insert(0, _Patch())
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
