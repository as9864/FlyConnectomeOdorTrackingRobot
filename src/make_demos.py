"""README / GitHub Pages용 실험 데모 GIF 만들기.

같은 시드(같은 출발점, 같은 플룸 난수)에서 여러 회로를 나란히 돌려 GIF로 저장한다.
  compare   : V1~V4 네 회로 비교 (큰 실험장 8x4 m)
  odor      : V4 정상 vs 냄새 차단(ORN 절제) (큰 실험장)
  lesion    : V4 절제 실험 - 정상, PN, FB 접선뉴런(FBT), LHN 절제 (작은 실험장 4x2 m)
  v1trap    : V1 정상 vs 냄새 차단 (작은 실험장) - 냄새 없이도 찾는 '맹목 탐색' 함정
  surge     : V4 vs surge-cast(손 설계 규칙) (큰 실험장)

사용법:
  python3 src/make_demos.py data --demo compare --seed 1007
  python3 src/make_demos.py data --scan large      # 데모에 쓸 시드 고르기(시드별 성공 여부 표)
결과: docs/assets/demo_<demo>.gif
회로 설정(odor_gain, cx_gate)은 results/separation/summary.csv(run_separation.py가 고른 값)를 그대로 쓴다.
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

import connectome
from controllers import ConnectomeController, SurgeCast
from run_separation import VARIANTS
from sim import PuffPlume, Robot, run_trial

ARENAS = {"small": dict(arena=(4.0, 2.0), source=(0.3, 1.0), T=120.0),
          "large": dict(arena=(8.0, 4.0), source=(0.5, 2.0), T=240.0)}
LABEL = {"V1_no_separation": "V1 no separation", "V2_output_only": "V2 output-only",
         "V3_types_no_isolation": "V3 cell types, no path isolation", "V4_full_separation": "V4 full separation (ours)"}
COLOR = {"V1_no_separation": "#8c8c8c", "V2_output_only": "#d08c2b", "V3_types_no_isolation": "#3f7fbf",
         "V4_full_separation": "#c0392b", "surge": "#2e8b57"}

_NETS = {}


def controller(data, variant, lesion=()):
    tuned = pd.read_csv("results/separation/summary.csv").drop_duplicates("variant").set_index("variant")
    gain, gate = tuned.loc[variant, "odor_gain"], tuned.loc[variant, "cx_gate"]
    groups, iso = {n: (g, i) for n, g, i in VARIANTS}[variant]
    key = (variant, gate)
    if key not in _NETS:
        _NETS[key] = connectome.build_from_flywire(
            f"{data}/connections_princeton.csv.gz", f"{data}/classification.csv.gz", groups,
            cell_types_csv=f"{data}/consolidated_cell_types.csv.gz", cx_gate=gate, isolate=iso)
    return ConnectomeController(_NETS[key], lesion=lesion, cast_osc=False, odor_gain=gain, deriv_gain=gain / 4)


def record(ctl, seed, arena, source, T, dt=0.05, every=10, wind=0.3):
    """sim.run_trial 과 같은 순서로 난수를 써서 같은 시드면 같은 결과가 나오게 한다."""
    rng = np.random.default_rng(seed)
    plume = PuffPlume(source=source, wind=wind, arena=arena, rng=rng)
    for _ in range(int(max(15.0, (arena[0] - 0.5) / wind) / dt)):
        plume.step(dt)
    start = (rng.uniform(0.7 * arena[0], 0.9 * arena[0]), rng.uniform(0.2 * arena[1], 0.8 * arena[1]),
             rng.uniform(-np.pi, np.pi))
    robot = Robot(*start, rng=rng)
    ctl.reset()
    frames, xs, ys, found = [], [], [], None
    for k in range(int(T / dt)):
        plume.step(dt)
        cL, cR = plume.concentration(robot.sensor_points())
        L, R = robot.sL.read(cL, dt), robot.sR.read(cR, dt)
        v, w = ctl.act(L, R, robot.theta, dt)
        robot.move(v, w, dt, plume.arena)
        xs.append(robot.x); ys.append(robot.y)
        hit = np.hypot(robot.x - source[0], robot.y - source[1]) < 0.3
        if k % every == 0 or hit:
            frames.append(dict(t=(k + 1) * dt, puffs=plume.pos.copy(), age=plume.age.copy(), n=len(xs),
                               th=robot.theta, odor=max(L, R)))
        if hit:
            found = (k + 1) * dt
            break
    return dict(frames=frames, x=np.array(xs), y=np.array(ys), found=found)


def make_gif(panels, arena_key, seed, out, title, fps=15, dpi=80, ncols=2, max_frames=None, every=None):
    cfg = ARENAS[arena_key]
    aw, ah = cfg["arena"]
    every = every or (20 if aw <= 4 else 40)  # 프레임 간격(스텝): 작은 실험장 1 s, 큰 실험장 2 s
    runs = [(lab, col, record(ctl, seed, cfg["arena"], cfg["source"], cfg["T"], every=every)) for lab, col, ctl in panels]
    n = max(len(r["frames"]) for _, _, r in runs) + fps  # 마지막 장면을 잠깐 멈춰 보여 준다
    if max_frames:
        n = min(n, max_frames)
    nrows = int(np.ceil(len(runs) / ncols))
    pw = 4.6 if aw > 4 else 4.4
    fig, axes = plt.subplots(nrows, ncols, figsize=(pw * ncols, pw * ah / aw * nrows + 0.9), squeeze=False)
    fig.suptitle(title, fontsize=12, fontweight="bold", y=0.995)
    art = []
    for ax, (lab, col, r) in zip(axes.flat, runs):
        ax.set_xlim(0, aw); ax.set_ylim(0, ah); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_facecolor("#fbfaf7")
        for s in ax.spines.values():
            s.set_color("#bbbbbb")
        ax.plot(*cfg["source"], marker="*", color="#e74c3c", ms=13, zorder=6)
        ax.add_patch(plt.Circle(cfg["source"], 0.3, fill=False, ls="--", color="#e74c3c", lw=0.8))
        ax.annotate("", xy=(aw * 0.97, ah * 0.06), xytext=(aw * 0.82, ah * 0.06),
                    arrowprops=dict(arrowstyle="->", color="#555555"))
        ax.text(aw * 0.82, ah * 0.1, "wind", fontsize=8, color="#555555")
        sc = ax.scatter([], [], s=10, c="#7d5ba6", alpha=0.18, lw=0)
        path, = ax.plot([], [], "-", color=col, lw=1.6)
        body, = ax.plot([], [], "o", color="#222222", ms=6, zorder=7)
        head, = ax.plot([], [], "-", color="#f39c12", lw=2.2, zorder=8)
        tt = ax.text(0.02 * aw, 0.9 * ah, "", fontsize=9, fontweight="bold")
        ax.set_title(lab, fontsize=10, color=col, fontweight="bold", pad=9)
        for a_ in (sc, path, body, head):
            a_.set_clip_on(True); a_.set_clip_box(ax.bbox)
        art.append((ax, sc, path, body, head, tt, r, lab, col))
    for ax in list(axes.flat)[len(runs):]:
        ax.axis("off")
    fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=2.5)
    scale = 0.15 * aw / 4

    def update(i):
        for ax, sc, path, body, head, tt, r, lab, col in art:
            fr = r["frames"][min(i, len(r["frames"]) - 1)]
            sc.set_offsets(fr["puffs"] if len(fr["puffs"]) else np.zeros((0, 2)))
            sc.set_sizes((6 + 50 * np.sqrt(fr["age"])) * (4 / aw) ** 2)
            x, y = r["x"][:fr["n"]], r["y"][:fr["n"]]
            path.set_data(x, y)
            body.set_data([x[-1]], [y[-1]])
            head.set_data([x[-1], x[-1] + scale * np.cos(fr["th"])], [y[-1], y[-1] + scale * np.sin(fr["th"])])
            done = r["found"] is not None and i >= len(r["frames"]) - 1
            if done:
                tt.set_text(f"FOUND  {r['found']:.0f} s"); tt.set_color("#1e8449")
            elif i >= len(r["frames"]) - 1:
                tt.set_text(f"not found ({cfg['T']:.0f} s)"); tt.set_color("#7f8c8d")
            else:
                tt.set_text(f"t = {fr['t']:.0f} s"); tt.set_color("#333333")
        return []

    anim = FuncAnimation(fig, update, frames=n, interval=1000 / fps)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    anim.save(out, writer=PillowWriter(fps=fps), dpi=dpi)
    plt.close(fig)
    shrink(out)
    print("saved", out, f"{os.path.getsize(out) / 1e6:.1f} MB", "frames", n,
          [(lab, r["found"]) for lab, _, r in runs], flush=True)


def shrink(path):
    """ffmpeg가 있으면 64색 팔레트로 다시 인코딩해 용량을 절반 정도로 줄인다(없으면 그대로 둔다)."""
    import shutil
    import subprocess
    if not shutil.which("ffmpeg"):
        return
    tmp = path + ".tmp.gif"
    vf = "split[a][b];[a]palettegen=max_colors=64:stats_mode=diff[p];[b][p]paletteuse=dither=none:diff_mode=rectangle"
    if subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", path, "-vf", vf, tmp]).returncode == 0:
        os.replace(tmp, path)


def demos(data, name):
    V = [v for v, _, _ in VARIANTS]
    if name == "compare":
        return ("large", "Same seed, four ways to cut the connectome (8x4 m arena)",
                [(LABEL[v], COLOR[v], controller(data, v)) for v in V], 2)
    v4 = "V4_full_separation"
    if name == "odor":
        return ("large", "V4: intact vs odor blocked (ORN lesion)",
                [("V4 intact", COLOR[v4], controller(data, v4)),
                 ("V4 odor blocked", "#7f8c8d", controller(data, v4, ("ORN_L", "ORN_R")))], 2)
    if name == "lesion":
        return ("small", "V4 lesions: which cell types does tracking need? (4x2 m arena)",
                [("V4 intact", COLOR[v4], controller(data, v4)),
                 ("PN lesion", "#7f8c8d", controller(data, v4, ("PN_L", "PN_R"))),
                 ("FB tangential (FBT) lesion", "#7f8c8d", controller(data, v4, ("FBT",))),
                 ("LHN lesion", "#3f7fbf", controller(data, v4, ("LHN",)))], 2)
    if name == "v1trap":
        v1 = "V1_no_separation"
        return ("small", "V1 trap: finds the source even with odor blocked (4x2 m arena)",
                [("V1 intact", COLOR[v1], controller(data, v1)),
                 ("V1 odor blocked", "#7f8c8d", controller(data, v1, ("ORN_L", "ORN_R")))], 2)
    if name == "surge":
        return ("large", "Connectome circuit vs hand-designed surge-cast (8x4 m arena)",
                [("V4 connectome (no learning)", COLOR[v4], controller(data, v4)),
                 ("surge-cast (hand-designed)", COLOR["surge"], SurgeCast())], 2)
    raise SystemExit(f"unknown demo {name}")


def scan(data, arena_key, seeds):
    cfg = ARENAS[arena_key]
    V = [v for v, _, _ in VARIANTS]
    ctls = {v: controller(data, v) for v in V}
    ctls["V4_odor_blocked"] = controller(data, "V4_full_separation", ("ORN_L", "ORN_R"))
    ctls["V1_odor_blocked"] = controller(data, "V1_no_separation", ("ORN_L", "ORN_R"))
    for les in [("PN_L", "PN_R"), ("FBT",), ("LHN",)]:
        ctls["V4-" + "-".join(les)] = controller(data, "V4_full_separation", les)
    ctls["surge"] = SurgeCast()
    rows = []
    for s in seeds:
        row = dict(seed=s)
        for k, c in ctls.items():
            ok, t, _ = run_trial(c, seed=s, T=cfg["T"], arena=cfg["arena"], source=cfg["source"])
            row[k] = round(t) if ok else -1
        rows.append(row)
        print(row, flush=True)
    pd.DataFrame(rows).to_csv(f"scan_{arena_key}.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--demo", choices=["compare", "odor", "lesion", "v1trap", "surge"])
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--scan", choices=list(ARENAS))
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--dpi", type=int, default=80)
    ap.add_argument("--every", type=int, help="프레임 간격(시뮬레이션 스텝 0.05 s 단위)")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.scan:
        scan(a.data, a.scan, range(1000, 1000 + a.seeds))
        return
    arena_key, title, panels, ncols = demos(a.data, a.demo)
    make_gif(panels, arena_key, a.seed, a.out or f"docs/assets/demo_{a.demo}.gif", title,
             fps=a.fps, dpi=a.dpi, ncols=ncols, every=a.every)


if __name__ == "__main__":
    main()
