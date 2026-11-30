import importlib.util
from pathlib import Path
import runpy
import sys

sys.path.insert(0, str(Path.cwd()))
if __name__ == '__main__':
    name = 'Aebs.vision_sls.rollout'
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name('rollout.py'))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    runpy.run_module('Aebs.paper_comparison.precision_compare', run_name='__main__')
