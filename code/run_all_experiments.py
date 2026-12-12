# -*- coding: utf-8 -*-
"""Run all numerical experiments (E1--E8).

Usage
-----
    python -I code/run_all_experiments.py
    python -I code/run_all_experiments.py --quick
    python -I code/run_all_experiments.py --only E1,E3
"""
import importlib
import inspect
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.join(HERE, 'experiments')
sys.path.insert(0, HERE)
sys.path.insert(0, EXP)

import common  # noqa: E402


ORDER = ['E8', 'E3', 'E1', 'E2', 'E4', 'E7', 'E6', 'E5']
MODULES = {
    'E1': 'e1_temporal',
    'E2': 'e2_spatial',
    'E3': 'e3_area',
    'E4': 'e4_energy',
    'E5': 'e5_longtime',
    'E6': 'e6_newton',
    'E7': 'e7_mesh',
    'E8': 'e8_regression',
}


def main():
    quick = '--quick' in sys.argv
    common.QUICK = quick
    only = None
    for i, a in enumerate(sys.argv):
        if a == '--only' and i + 1 < len(sys.argv):
            only = [x.strip().upper() for x in sys.argv[i + 1].split(',')
                    if x.strip()]
    todo = [e for e in ORDER if (only is None or e in only)]
    common.ensure_dirs()
    log = []
    t_all = time.perf_counter()
    print("=" * 72)
    print("BGN2_AreaPreserving_PowerFlow -- numerical experiments")
    print("quick =", quick, "  order =", todo)
    print("=" * 72)
    for tag in todo:
        modname = MODULES[tag]
        print(f"\n##### {tag} ({modname}) #####")
        t0 = time.perf_counter()
        try:
            mod = importlib.import_module(modname)
            if 'quick' in inspect.signature(mod.main).parameters:
                rc = mod.main(quick=quick)
            else:
                rc = mod.main()
        except Exception:
            traceback.print_exc()
            rc = 1
        dt = time.perf_counter() - t0
        log.append(dict(experiment=tag, module=modname, rc=int(rc),
                        wall_s=round(dt, 2)))
        print(f"##### {tag} finished rc={rc} in {dt:.1f}s #####")
        if rc != 0:
            print(f"Stopping: {tag} returned {rc}")
            break
    total = time.perf_counter() - t_all
    common.save_json(dict(quick=quick, order=todo, total_wall_s=round(total, 2),
                          code_version=common.code_version(),
                          experiments=log),
                     os.path.join(common.LOG, 'run_all.json'))
    ok = all(x['rc'] == 0 for x in log) and len(log) == len(todo)
    print("\n" + "=" * 72)
    print(f"TOTAL {total:.1f}s   {'ALL DONE' if ok else 'SOME EXPERIMENTS FAILED'}")
    for x in log:
        print(f"  {x['experiment']}: rc={x['rc']}  {x['wall_s']}s")
    print("=" * 72)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
