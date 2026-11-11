"""V1~V4 전체 비교 (최종논문): 두 실험장 x 모든 절제 조건 x 50회.

run_separation.py 가 고른 (odor_gain, cx_gate) 를 그대로 쓴다.
사용법: python3 src/full_compare.py data [--trials 50] [--procs 4]
결과: results/separation/full_compare.csv (조건별 성공률, 중앙 도착 시간, 경로 효율, 성공 횟수)
"""
import argparse
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

import connectome
from controllers import ConnectomeController
from run_separation import VARIANTS, groups_nodes
from sim import run_trial

ARENAS = {"small_4x2": dict(arena=(4.0, 2.0), source=(0.3, 1.0), T=120.0),
          "large_8x4": dict(arena=(8.0, 4.0), source=(0.5, 2.0), T=240.0)}
LESIONS = [(), ("ORN_L", "ORN_R"), ("PN_L", "PN_R"), ("LHN",), ("MBON",), ("FBT",), ("CX_L", "CX_R")]
D, TRIALS = None, 50


def job(args):
    name, groups, iso, gain, gate, les, aname = args
    files = (f"{D}/connections_princeton.csv.gz", f"{D}/classification.csv.gz")
    net = connectome.build_from_flywire(*files, groups, cell_types_csv=f"{D}/consolidated_cell_types.csv.gz",
                                        cx_gate=gate, isolate=iso)
    ctl = ConnectomeController(net, lesion=les, cast_osc=False, odor_gain=gain, deriv_gain=gain / 4)
    cfg = ARENAS[aname]
    res = []
    for s in range(1000, 1000 + TRIALS):
        ok, t, tr = run_trial(ctl, seed=s, T=cfg["T"], arena=cfg["arena"], source=cfg["source"])
        path = np.sum(np.hypot(np.diff(tr[:, 1]), np.diff(tr[:, 2])))
        straight = np.hypot(tr[0, 1] - cfg["source"][0], tr[0, 2] - cfg["source"][1])
        res.append((ok, t, straight / max(path, 1e-6) if ok else 0.0))
    ok, t, eff = map(np.array, zip(*res))
    row = dict(variant=name, arena=aname, lesion="-".join(les) or "none", odor_gain=gain, cx_gate=gate,
               n_success=int(ok.sum()), success=ok.mean(), median_time=np.median(t), path_efficiency=eff.mean())
    print(row, flush=True)
    return row


def init(d, n):
    global D, TRIALS
    D, TRIALS = d, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--trials", type=int, default=50)
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    tuned = pd.read_csv("results/separation/summary.csv").drop_duplicates("variant").set_index("variant")
    jobs = []
    for name, groups, iso in VARIANTS:
        g, gate = tuned.loc[name, "odor_gain"], tuned.loc[name, "cx_gate"]
        nodes = groups_nodes(groups)
        for les in LESIONS:
            if all(n in nodes for n in les):
                for aname in ARENAS:
                    jobs.append((name, groups, iso, g, gate, les, aname))
    with Pool(a.procs, initializer=init, initargs=(a.data, a.trials)) as p:
        rows = p.map(job, jobs, chunksize=1)
    pd.DataFrame(rows).to_csv("results/separation/full_compare.csv", index=False)


if __name__ == "__main__":
    main()
