"""Evaluate complete repeat partitions and skip only previously completed evaluations."""
import time
from evaluate import run
from settings import *
def main():
    remaining={(ds,s) for ds in DATASETS for s in SEEDS}
    while remaining:
        for ds,seed in sorted(remaining):
            loc=run_dir(ds,seed)
            if not all((loc/m/f'outer_{f}'/'complete.json').exists() for m in NAMES for f in range(5)):continue
            run(ds,seed)
            remaining.remove((ds,seed));print('evaluated',ds,seed,flush=True)
        if remaining:time.sleep(6)
if __name__=='__main__':main()

