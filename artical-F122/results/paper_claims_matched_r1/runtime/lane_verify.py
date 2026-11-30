import importlib.util
from pathlib import Path
import runpy
import sys
sys.path.insert(0,str(Path.cwd()))
if __name__ == '__main__':
    from Aebs.lane_keeping import core
    from Aebs.paper_comparison.spvt_task_own_barrier import configure
    configure()
    name='Aebs.lane_keeping.verify_learned'
    spec=importlib.util.spec_from_file_location(name,Path(__file__).with_name('verify_learned.py'))
    m=importlib.util.module_from_spec(spec)
    sys.modules[name]=m
    spec.loader.exec_module(m)
    runpy.run_module('Aebs.paper_comparison.lane_paper_metrics',run_name='__main__')
