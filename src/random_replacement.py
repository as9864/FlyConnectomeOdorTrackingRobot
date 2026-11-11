"""FBT 노드(중계 세포유형) 선택의 순환 논리를 확인하는 무작위 대체 대조 실험 (최종논문 4-4절).

V4(완전 분리) 회로에서 FBT 노드만 무작위로 고른 세포유형 4개로 바꾸고, 원래 회로와 똑같은 튜닝·평가 절차를 돌린다.
  pool=fb  : FB 접선뉴런 세포유형(FB\\d+...) 중 무작위 4종 (원래 4종 제외)
  pool=all : 전체 세포유형(뉴런 2개 이상) 중 무작위 4종 (모델 그룹 세포유형 제외)
지표: 작은/큰 실험장 정상 성공률, 냄새 차단(ORN 절제) 성공률, 냄새 기여도.

사용법: python3 src/random_replacement.py data [--sets 10] [--trials 50] [--procs 4]
결과: results/separation/random_replacement.csv
"""
import argparse
import itertools
import json
import os
import re
import tempfile
from multiprocessing import Pool

import numpy as np
import pandas as pd

import connectome
from controllers import ConnectomeController
from run_separation import GAINS, GATES
from sim import run_trial

ARENAS = {"small_4x2": dict(arena=(4.0, 2.0), source=(0.3, 1.0), T=120.0),
          "large_8x4": dict(arena=(8.0, 4.0), source=(0.5, 2.0), T=240.0)}
ORIG = ["FB2H_a", "FB2H_b", "FB5AB", "FB1G"]
EXCLUDE = set(ORIG) | {"LHCENT3", "MBON30", "MBON09", "MBON11", "MBON01", "PFL3", "DNa02", "DNp09"}
D = None


def run_set(job):
    pool, k, types, tune_n, test_n = job
    groups = json.load(open("configs/groups.json"))
    groups["FBT"] = {"cell_type": "|".join(re.escape(t) for t in types)}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(groups, f)
        gpath = f.name
    files = (f"{D}/connections_princeton.csv.gz", f"{D}/classification.csv.gz")
    nets = {g: connectome.build_from_flywire(*files, gpath, cell_types_csv=f"{D}/consolidated_cell_types.csv.gz",
                                              cx_gate=g, isolate=True) for g in GATES}
    os.unlink(gpath)
    best = None
    for gain, gate in itertools.product(GAINS, GATES):
        ctl = ConnectomeController(nets[gate], cast_osc=False, odor_gain=gain, deriv_gain=gain / 4)
        sr = np.mean([run_trial(ctl, seed=s)[0] for s in range(tune_n)])
        if best is None or sr > best[0]:
            best = (sr, gain, gate)
    _, gain, gate = best
    row = dict(pool=pool, set=k, types="|".join(types), odor_gain=gain, cx_gate=gate, tune_success=best[0])
    for aname, cfg in ARENAS.items():
        for tag, les in (("intact", ()), ("blocked", ("ORN_L", "ORN_R"))):
            ctl = ConnectomeController(nets[gate], lesion=les, cast_osc=False, odor_gain=gain, deriv_gain=gain / 4)
            row[f"{aname}_{tag}"] = np.mean([run_trial(ctl, seed=s, T=cfg["T"], arena=cfg["arena"],
                                                       source=cfg["source"])[0]
                                             for s in range(1000, 1000 + test_n)])
    print(row, flush=True)
    return row


def init(d):
    global D
    D = d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--sets", type=int, default=10)
    ap.add_argument("--trials", type=int, default=50)
    ap.add_argument("--tune-trials", type=int, default=30)
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    ct = pd.read_csv(f"{a.data}/consolidated_cell_types.csv.gz")
    vc = ct.primary_type.dropna().value_counts()
    vc = vc[~vc.index.isin(EXCLUDE)]
    fb = sorted(vc[vc.index.str.fullmatch(r"FB\d+[A-Za-z].*")].index)
    allt = sorted(vc[vc >= 2].index)
    rng = np.random.default_rng(2026)
    jobs = [("original", 0, ORIG, a.tune_trials, a.trials)]
    for k in range(a.sets):
        jobs.append(("fb", k, list(rng.choice(fb, 4, replace=False)), a.tune_trials, a.trials))
    for k in range(a.sets):
        jobs.append(("all", k, list(rng.choice(allt, 4, replace=False)), a.tune_trials, a.trials))
    with Pool(a.procs, initializer=init, initargs=(a.data,)) as p:
        rows = p.map(run_set, jobs, chunksize=1)
    df = pd.DataFrame(rows)
    for ar in ARENAS:
        df[f"{ar}_odor_contrib"] = df[f"{ar}_intact"] - df[f"{ar}_blocked"]
    os.makedirs("results/separation", exist_ok=True)
    df.to_csv("results/separation/random_replacement.csv", index=False)
    print(df.groupby("pool")[[c for c in df.columns if c.startswith(("small", "large"))]].agg(["mean", "std"]).T)


if __name__ == "__main__":
    main()
