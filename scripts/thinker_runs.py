"""List the training runs on thinker, and plot them against each other.

    export MICRODUCK_TRAIN_HOST=user@address        # default: thinker

    uv run scripts/thinker_runs.py list
    uv run scripts/thinker_runs.py plot 1 3         # numbers from `list`
    uv run scripts/thinker_runs.py plot 12-23_06-10 load   # or any unique part of the name
    uv run scripts/thinker_runs.py plot --out cmp.png --max-iter 2000 1 2

Only reads from thinker. Metrics are cached in logs/thinker/ (git-ignored).
Reward plots cannot tell walking from standing still: check the speed too.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CACHE = REPO / "logs" / "thinker"
REMOTE_REPO = "repos/microduck_rl"  # relative to the home directory on thinker
NUM_JOINTS = 15

# Runs on thinker with its system Python, so standard library only.
REMOTE_LIST = r'''
import glob, json, os, re, time
out = []
for d in glob.glob("logs/rsl_rl/*/*/"):
    try:
        env, agent = (open(d + "params/%s.yaml" % n).read() for n in ("env", "agent"))
    except OSError:
        continue
    its = [int(m[1]) for m in (re.fullmatch(r"model_(\d+)\.pt", f) for f in os.listdir(d)) if m]
    events = glob.glob(d + "events.out.tfevents.*")
    find = lambda pattern, text: (re.search(pattern, text) or [None, None])[1]
    frozen = re.search(r"^ +frozen:.*\n((?: +- \d+\n)+)", agent, re.M)
    out.append(dict(
        path=d.rstrip("/"), last=max(its, default=None),
        frozen=len(re.findall(r"- \d+", frozen[1])) if frozen else 0,
        motor=find(r"motor_name: (\w+)", env), json=find(r"json_path: (\S+)", env),
        envs=find(r"num_envs: (\d+)", env), load=bool(re.search(r"^  servo_load:", env, re.M)),
        shoves=bool(re.search(r"^  push_robot:", env, re.M)), dr="randomize_mass_inertia:" in env,
        age=time.time() - max(map(os.path.getmtime, events)) if events else None))
print(json.dumps(out))
'''

COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
PANELS = (  # tag, title, scale
    ("Train/mean_episode_length", "Episode length (s)", 0.02),
    ("fall", "Episodes ending in a fall (%)", 1),
    ("Episode_Reward/track_linear_velocity", "Following speed commands (reward)", 1),
    ("Episode_Reward/track_angular_velocity", "Following turn commands (reward)", 1),
    ("Episode_Reward/air_time", "Stepping (air time reward)", 1),
    ("Episode_Reward/action_rate_l2", "Jerky-motion penalty (reward)", 1),
    ("Episode_Reward/servo_load", "Servo load penalty (reward)", 1),
    ("Train/mean_reward", "Total reward (only comparable with equal rewards)", 1),
)


def ssh_command():
    # HostKeyAlias: the same known_hosts entry whether thinker is given by name or address.
    return ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "-o", "HostKeyAlias=thinker"]


def get_runs(host):
    r = subprocess.run([*ssh_command(), host, f"cd {REMOTE_REPO} && python3 -I -"],
                       input=REMOTE_LIST, text=True, capture_output=True)
    if r.returncode:
        sys.exit(f"Could not list runs on {host}: {r.stderr.strip()}\nSet MICRODUCK_TRAIN_HOST or --host.")
    runs = sorted(json.loads(r.stdout), key=lambda x: x["path"].split("/")[-1])
    for i, x in enumerate(runs, 1):
        x["n"], x["name"] = i, x["path"].split("/")[-1]
        servo = Path(x["json"]).stem.split("_")[0] if x["json"] not in (None, "null") else x["motor"]
        x["what"] = f"{servo} {NUM_JOINTS - x['frozen']}j" + (" +load" if x["load"] else "")
        x["active"] = x["age"] is not None and x["age"] < 120
    return runs


def ago(s):
    return "-" if s is None else f"{s / 60:.0f} min" if s < 5400 else f"{s / 3600:.0f} h" if s < 172800 else f"{s / 86400:.0f} d"


def print_runs(runs):
    w = max((len(r["name"]) for r in runs), default=4)
    print(f"{'#':>3} {'run':{w}} {'servos':18} {'envs':>5} {'DR':3} {'last ckpt':>9}  updated")
    for r in runs:
        print(f"{r['n']:>3} {r['name']:{w}} {r['what']:18} {r['envs'] or '-':>5} {'on' if r['dr'] else 'off':3} "
              f"{'-' if r['last'] is None else r['last']:>9}  {'RUNNING' if r['active'] else ago(r['age']) + ' ago'}")


def select(runs, wanted):
    picked = []
    for w in wanted:
        hits = [r for r in runs if r["n"] == int(w)] if w.isdigit() else [r for r in runs if w in r["path"]]
        if len(hits) != 1:
            sys.exit(f"'{w}' matches {len(hits)} runs: {', '.join(r['name'] for r in hits) or 'none'}")
        if hits[0] not in picked:
            picked.append(hits[0])
    if len(picked) > len(COLORS):
        sys.exit(f"At most {len(COLORS)} runs per plot.")
    return picked


def fetch(host, run):
    dest = CACHE / run["path"].removeprefix("logs/rsl_rl/")
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(["rsync", "-a", "-e", " ".join(ssh_command()), "--include=events.out.tfevents.*", "--exclude=*",
                    f"{host}:{REMOTE_REPO}/{run['path']}/", f"{dest}/"], check=True)
    return dest


def plot(host, runs, out, max_iter, window, show):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    def smooth(v):
        k = np.ones(min(window, len(v)))
        return np.convolve(v, k, "same") / np.convolve(np.ones_like(v), k, "same")

    data = {}
    for r in runs:
        acc = EventAccumulator(str(fetch(host, r)), size_guidance={"scalars": 0})
        acc.Reload()
        t = {tag: np.array([(e.step, e.value) for e in acc.Scalars(tag)]).T for tag in acc.Tags()["scalars"]}
        t = {tag: (xy[0], smooth(xy[1])) for tag, xy in t.items()}
        if "Episode_Termination/fell_over" in t and "Episode_Termination/time_out" in t:
            (x, fell), (_, timeout) = t["Episode_Termination/fell_over"], t["Episode_Termination/time_out"]
            n = min(len(fell), len(timeout))
            t["fall"] = x[:n], 100 * fell[:n] / np.maximum(fell[:n] + timeout[:n], 1e-9)
        if "Train/mean_reward" not in t:
            print(f"No metrics yet, skipping {r['name']}")
            continue
        data[r["name"]] = t
    runs = [r for r in runs if r["name"] in data]
    if not runs:
        sys.exit("Nothing to plot.")

    ink, muted, grid = "#191919", "#666666", "#e3e3e0"
    plt.rcParams.update({"font.size": 10, "text.color": ink, "xtick.color": muted, "ytick.color": muted})
    panels = [p for p in PANELS if any(p[0] in t for t in data.values())]
    rows = (len(panels) + 1) // 2
    head = 0.75 + 0.24 * len(runs)  # inches for the title and legend
    height = 2.75 * rows + head
    fig, axes = plt.subplots(rows, 2, figsize=(11.5, height), squeeze=False)
    for ax, (tag, title, scale) in zip(axes.flat, panels):
        for r, color in zip(runs, COLORS):
            if tag not in data[r["name"]]:
                continue
            x, y = data[r["name"]][tag]
            keep = x <= (max_iter or np.inf)
            ax.plot(x[keep], y[keep] * scale, color=color, lw=1.8)
            ax.plot(x[keep][-1:], y[keep][-1:] * scale, "o", ms=5, color=color)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
        ax.grid(axis="y", color=grid, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_xlim(left=0)
        ax.tick_params(length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    for ax in axes.flat[max(len(panels) - 2, 0):len(panels)]:
        ax.set_xlabel("Training iteration", color=muted)
    fig.text(0.05, 1 - 0.25 / height, f"Training runs on thinker ({window}-iteration average)",
             fontsize=14, fontweight="bold", va="top")
    handles = [plt.Line2D([], [], color=c, lw=2.5) for _, c in zip(runs, COLORS)]
    labels = [f"{r['what']}, {r['envs']} envs   {r['name']}{'  (running)' if r['active'] else ''}" for r in runs]
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.042, 1 - 0.5 / height), frameon=False)
    fig.subplots_adjust(left=0.06, right=0.97, top=1 - (head + 0.25) / height, bottom=0.5 / height, hspace=0.32, wspace=0.16)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(out)
    if show and sys.platform == "darwin":
        subprocess.run(["open", str(out)])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default=os.environ.get("MICRODUCK_TRAIN_HOST", "thinker"))
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="list the runs")
    q = sub.add_parser("plot", help="plot one or more runs")
    q.add_argument("runs", nargs="+", help="number from `list`, or a unique part of the run's path")
    q.add_argument("--out", type=Path, help="default: logs/thinker/plots/<time>.png")
    q.add_argument("--max-iter", type=int, help="cut the x axis, to compare runs of different length")
    q.add_argument("--window", type=int, default=15, help="iterations to average over")
    q.add_argument("--no-open", action="store_true", help="do not open the image")
    a = p.parse_args()
    runs = get_runs(a.host)
    if a.cmd == "list":
        print_runs(runs)
    else:
        out = a.out or CACHE / "plots" / f"{time.strftime('%Y-%m-%d_%H-%M-%S')}.png"
        plot(a.host, select(runs, a.runs), out, a.max_iter, a.window, not a.no_open)


if __name__ == "__main__":
    main()
