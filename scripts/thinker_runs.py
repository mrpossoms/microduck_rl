"""Train on thinker, and list, plot and play the runs there.

    export MICRODUCK_TRAIN_HOST=user@address        # default: thinker

    uv run scripts/thinker_runs.py list
    uv run scripts/thinker_runs.py plot 1 3         # numbers from `list`
    uv run scripts/thinker_runs.py plot 12-23_06-10 load   # or any unique part of the name
    uv run scripts/thinker_runs.py plot --out cmp.png --max-iter 2000 1 2
    uv run scripts/thinker_runs.py plot 2 load --watch     # live window, redrawn every 30 s

    uv run scripts/thinker_runs.py play load               # newest checkpoint of a run, in the viewer
    uv run scripts/thinker_runs.py play 2 --iter 2000 --no-shoves

`play` takes the task and the locked joints from the run's saved settings, so a policy is
always shown on the robot it was trained on. The rest (rewards, gains) is this checkout's.

    uv run scripts/thinker_runs.py train Mjlab-Velocity-Flat-MicroDuck --iters 3000
    uv run scripts/thinker_runs.py train <TASK> --branch <BRANCH> -- --agent.seed 1   # extra train flags
    uv run scripts/thinker_runs.py status                  # what is training, how far, until when
    uv run scripts/thinker_runs.py logs -f
    uv run scripts/thinker_runs.py stop [RUN]

`train` uses the pushed commit of the branch you are on (or --branch). It gives that commit its own
folder on thinker, does a 5-iteration smoke test there, shows what will be trained and asks before
starting. The run lives in tmux on thinker, so it survives a lost connection. MICRODUCK_* variables
are passed on. Two runs can train at once, if the GPU has the memory; name one for `logs` or `stop`.

The other commands only read from thinker. Metrics and checkpoints are cached in logs/thinker/ (git-ignored).
Reward plots cannot tell walking from standing still: check the speed too.
"""

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CACHE = REPO / "logs" / "thinker"
REMOTE_REPO = "repos/microduck_rl"  # relative to the home directory on thinker
REMOTE_CODE = "repos/microduck_runs"  # one git worktree per trained commit; outputs go to REMOTE_REPO/logs
MAX_RUNS = 2
GPU_MIB_PER_RUN = 4500  # 4096 envs take about 4100
NUM_JOINTS = 15

# Runs on thinker with its system Python, so standard library only.
REMOTE_LIST = r'''
import glob, json, os, re, subprocess, time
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
        path=d.rstrip("/"), its=sorted(its), last=max(its, default=None),
        frozen=[int(j) for j in re.findall(r"- (\d+)", frozen[1])] if frozen else [],
        max_iter=int(find(r"(?m)^max_iterations: (\d+)", agent) or 0),
        terrain=find(r"terrain_type: (\w+)", env),
        mixed=sorted(set(re.findall(r"/(\w+?)_estimate_m6\.json", env))),
        motor=find(r"motor_name: (\w+)", env), json=find(r"json_path: (\S+)", env),
        envs=find(r"num_envs: (\d+)", env), load=bool(re.search(r"^  servo_load:", env, re.M)),
        walk=bool(re.search(r"^  air_time_moving:", env, re.M)),
        shoves=bool(re.search(r"^  push_robot:", env, re.M)), dr="randomize_mass_inertia:" in env,
        age=time.time() - max(map(os.path.getmtime, events)) if events else None))
# Which process trains which run: a run's folder is named after the time just after its process started.
def seconds(etime):  # [[days-]hours:]minutes:seconds
    days, _, rest = etime.rpartition("-")
    total = 0
    for part in rest.split(":"):
        total = total * 60 + int(part)
    return total + 86400 * int(days or 0)
procs = []
for line in subprocess.run(["ps", "-axo", "pid=,etime=,args="], capture_output=True, text=True).stdout.splitlines():
    pid, etime, args = (line.split(None, 2) + ["", ""])[:3]
    if re.match(r"\S*python\S* \S*/\.venv/bin/train ", args, re.I) and not args.endswith("--agent.max-iterations 5"):
        procs.append((time.time() - seconds(etime), int(pid)))
def started(run):
    try:
        return time.mktime(time.strptime(run["path"].split("/")[-1][:19], "%Y-%m-%d_%H-%M-%S"))
    except ValueError:
        return 0
for run in out:
    run["pid"] = None
for start, pid in sorted(procs, reverse=True):
    later = [run for run in out if run["pid"] is None and started(run) >= start - 2]
    if later:
        min(later, key=started)["pid"] = pid
print(json.dumps(out))
'''

# Shared by the remote bash scripts. The pattern matches the Python process of `train` only.
REMOTE_PRELUDE = r'''
set -u
unset PYTHONPATH  # the SEER Robotics install on thinker sets it, with an old protobuf that breaks training
cd "$HOME/$REPO" || exit 1
training_pids() { pgrep -f '^[^ ]*[pP]ython[^ ]* [^ ]*/\.venv/bin/train '; }
say_training() { for p in $(training_pids); do
    echo "Training since $(ps -o lstart= -p "$p" | xargs): $(ps -o args= -p "$p" | sed 's/^.*\/bin\/train/train/')"; done; }
UV=$(command -v uv || ls "$HOME"/.local/bin/uv "$HOME"/.cargo/bin/uv "$HOME"/.pyenv/versions/*/bin/uv 2>/dev/null | head -1)
'''

REMOTE_ROOM = r'''
code="$HOME/$CODE/${SHA:0:8}"
if [ "$(training_pids | wc -l)" -ge "$MAX" ]; then
    say_training; echo "That is the most at once ($MAX). Use stop, or wait."; exit 1
fi
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
[ "$free" -ge "$MIB" ] || { say_training; echo "Only $free MiB of GPU memory is free; a run needs $MIB."; exit 1; }
'''

# Give the commit its own folder and smoke-test it. Leaves the smoke run in $SMOKE for REMOTE_LIST.
REMOTE_PREPARE = REMOTE_PRELUDE + REMOTE_ROOM + r'''
[ -n "$UV" ] || { echo "uv not found"; exit 1; }
say_training
git fetch -q origin "$BRANCH" && git worktree prune || exit 1
# Folders unused for a day. Without --force, git keeps any with edits or new files in them.
for old in $(find "$HOME/$CODE" -mindepth 1 -maxdepth 1 -type d -mtime +0 2>/dev/null); do
    [ "$old" = "$code" ] || pgrep -f "$old/.venv/bin/train" > /dev/null || git worktree remove "$old"
done
[ -d "$code" ] || git worktree add -q --detach "$code" "$SHA" || exit 1
touch "$code"; cd "$code" || exit 1
if [ "$(git rev-parse HEAD)" != "$SHA" ] || [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    echo "$code on thinker was changed by hand; nothing started."; exit 1
fi
echo "Code: $code, $(git log -1 --format='%h %s')"
"$UV" run -q true || exit 1  # installs what this commit needs
[ -n "$SMOKE" ] || exit 0
rm -rf "$SMOKE" && mkdir -p "$SMOKE" || exit 1
echo "Smoke test (5 iterations)..."
if ! (cd "$SMOKE" && "$code/.venv/bin/train" "$TASK" "$@" --env.scene.num-envs 64 --agent.max-iterations 5 > smoke.log 2>&1); then
    tail -25 "$SMOKE/smoke.log"; echo "Smoke test failed; nothing started."; exit 1
fi
'''

# Runs the commit's own code, from the main folder so that every run ends up in its logs/.
REMOTE_START = REMOTE_PRELUDE + REMOTE_ROOM + r'''
[ "$(git -C "$code" rev-parse HEAD)" = "$SHA" ] || { echo "$code changed meanwhile; nothing started."; exit 1; }
mkdir -p logs/train; name="train-$(date +%Y%m%d-%H%M%S)"; log="logs/train/$name.log"
{ echo "# $BRANCH $SHA"; printf '# '; printf '%q ' "$@"; echo; } > "$log"
job="env -u PYTHONPATH"
for v in $(compgen -e | grep -E '^(MICRODUCK_|WANDB_MODE$)'); do job+=" $v=$(printf %q "${!v}")"; done
job+=" $(printf %q "$code/.venv/bin/train")$(printf ' %q' "$@") 2>&1 | tee -a $log"
before=$(training_pids)
new_pid() { training_pids | grep -vxF "${before:-none}" | head -1; }
tmux new-session -d -s "$name" -c "$PWD" "bash -c $(printf %q "$job")" || exit 1
for _ in $(seq 30); do [ -z "$(new_pid)" ] || break; sleep 1; done
sleep 5
[ -n "$(new_pid)" ] || { tail -20 "$log"; echo "It did not start."; exit 1; }
echo "Started in tmux session $name. On thinker: tmux attach -t $name"
'''

REMOTE_STATUS = REMOTE_PRELUDE + r'''
echo "GPU: $(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader | sed 's/$/ C/')"
say_training
'''

REMOTE_STOP = REMOTE_PRELUDE + r'''
training_pids | grep -qx "$PID" || { echo "It is no longer training."; exit 1; }
kill -INT "$PID"
for _ in $(seq 30); do kill -0 "$PID" 2>/dev/null || { echo "Stopped."; exit 0; }; sleep 1; done
echo "Still running after 30 s. On thinker: kill $PID"; exit 1
'''

REMOTE_LOGS = REMOTE_PRELUDE + r'''
if [ -n "$RUN" ]; then log=$(grep -lF "Logging experiment in directory: $RUN" logs/train/*.log 2>/dev/null | head -1)
else log=$(ls -t logs/train/*.log 2>/dev/null | head -1); fi
[ -n "$log" ] || { echo "No log: only runs started with this script have one."; exit 1; }
echo "$log"; exec tail -n "$LINES_" $FOLLOW "$log"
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


def remote(host, script, *args, capture=False, **env):
    """Run a bash script on thinker. ``env`` becomes variables, ``args`` its positional parameters."""
    sys.stdout.flush()  # keep our output and the remote's in order
    env = {"REPO": REMOTE_REPO, **env}
    cmd = ["env", *(f"{k}={v}" for k, v in env.items()), "bash", "-c", script, "thinker_runs", *args]
    return subprocess.run([*ssh_command(), "-o", "ServerAliveInterval=15", host, shlex.join(cmd)],
                          stdin=subprocess.DEVNULL, text=True, capture_output=capture)


def get_runs(host, where=REMOTE_REPO):
    r = subprocess.run([*ssh_command(), host, f"cd {where} && python3 -I -"],
                       input=REMOTE_LIST, text=True, capture_output=True)
    if r.returncode:
        raise ConnectionError(f"Could not list runs on {host}: {r.stderr.strip()}")
    runs = sorted(json.loads(r.stdout), key=lambda x: x["path"].split("/")[-1])
    for i, x in enumerate(runs, 1):
        x["n"], x["name"] = i, x["path"].split("/")[-1]
        x["servo"] = servo = Path(x["json"]).stem.split("_")[0] if x["json"] not in (None, "null") else x["motor"]
        x["what"] = f"{'+'.join([servo, *x['mixed']])} {NUM_JOINTS - len(x['frozen'])}j" + (" +load" if x["load"] else "") + (" +walk" if x["walk"] else "")
        x["active"] = x["pid"] is not None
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


def fetch(host, run, pattern="events.out.tfevents.*"):
    dest = CACHE / run["path"].removeprefix("logs/rsl_rl/")
    dest.mkdir(parents=True, exist_ok=True)
    # --inplace: a reader that has the file open (--watch) sees the new data.
    r = subprocess.run(["rsync", "-a", "--inplace", "-e", " ".join(ssh_command()), f"--include={pattern}", "--exclude=*",
                        f"{host}:{REMOTE_REPO}/{run['path']}/", f"{dest}/"], text=True, capture_output=True)
    if r.returncode:
        raise ConnectionError(f"Could not copy {run['name']}: {r.stderr.strip()}")
    return dest


def load(host, runs, window, readers):
    """Metrics per run name. ``readers`` keeps the open files, so a reload only reads what is new."""
    import numpy as np
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    def smooth(v):
        k = np.ones(min(window, len(v)))
        return np.convolve(v, k, "same") / np.convolve(np.ones_like(v), k, "same")

    data = {}
    for r in runs:
        dest = fetch(host, r)
        acc = readers.setdefault(r["name"], EventAccumulator(str(dest), size_guidance={"scalars": 0}))
        acc.Reload()
        t = {tag: np.array([(e.step, e.value) for e in acc.Scalars(tag)]).T for tag in acc.Tags()["scalars"]}
        t = {tag: (xy[0], smooth(xy[1])) for tag, xy in t.items()}
        if "Episode_Termination/fell_over" in t and "Episode_Termination/time_out" in t:
            (x, fell), (_, timeout) = t["Episode_Termination/fell_over"], t["Episode_Termination/time_out"]
            n = min(len(fell), len(timeout))
            t["fall"] = x[:n], 100 * fell[:n] / np.maximum(fell[:n] + timeout[:n], 1e-9)
        if "Episode_Reward/air_time_moving" in t:  # one stepping reward, moved from one term to the other
            (x, still), (_, moving) = t["Episode_Reward/air_time"], t["Episode_Reward/air_time_moving"]
            n = min(len(still), len(moving))
            t["Episode_Reward/air_time"] = x[:n], still[:n] + moving[:n]
        if "Train/mean_reward" in t:
            data[r["name"]] = t
        else:
            print(f"No metrics yet for {r['name']}")
    return data


def draw(fig, runs, data, max_iter, window, note=""):
    """Draw everything on ``fig``, replacing what was there. Sets the size only the first time."""
    import matplotlib.pyplot as plt
    import numpy as np

    first = not fig.axes
    fig.clear()
    colors = {r["name"]: c for r, c in zip(runs, COLORS)}  # by position in the request: stable while watching
    runs = [r for r in runs if r["name"] in data]

    ink, muted, grid = "#191919", "#666666", "#e3e3e0"
    plt.rcParams.update({"font.size": 10, "text.color": ink, "xtick.color": muted, "ytick.color": muted})
    panels = [p for p in PANELS if any(p[0] in t for t in data.values())]
    rows = (len(panels) + 1) // 2
    head = 0.75 + 0.24 * len(runs)  # inches for the title and legend
    height = 2.75 * rows + head
    if first:
        fig.set_size_inches(11.5, height)
    height = fig.get_figheight()  # the window may be smaller than asked, or resized
    axes = fig.subplots(rows, 2, squeeze=False)
    last = max(t["Train/mean_reward"][0][-1] for t in data.values())
    last = max(min(last, max_iter or last), 1)
    for ax, (tag, title, scale) in zip(axes.flat, panels):
        for r in runs:
            color = colors[r["name"]]
            if tag not in data[r["name"]]:
                continue
            x, y = data[r["name"]][tag]
            keep = x <= (max_iter or np.inf)
            ax.plot(x[keep], y[keep] * scale, color=color, lw=1.8)
            ax.plot(x[keep][-1:], y[keep][-1:] * scale, "o", ms=5, color=color)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
        ax.grid(axis="y", color=grid, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_xlim(0, last * 1.03)
        ax.tick_params(length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    for ax in axes.flat[max(len(panels) - 2, 0):len(panels)]:
        ax.set_xlabel("Training iteration", color=muted)
    fig.text(0.05, 1 - 0.25 / height, f"Training runs on thinker ({window}-iteration average){note}",
             fontsize=14, fontweight="bold", va="top")
    handles = [plt.Line2D([], [], color=c, lw=2.5) for c in (colors[r["name"]] for r in runs)]
    labels = [f"{r['what']}, {r['envs']} envs   {r['name']}{'  (running)' if r['active'] else ''}" for r in runs]
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.042, 1 - 0.5 / height), frameon=False)
    fig.subplots_adjust(left=0.06, right=0.97, top=1 - (head + 0.25) / height, bottom=0.5 / height, hspace=0.32, wspace=0.16)


def plot(host, wanted, out, max_iter, window, show):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = select(get_runs(host), wanted)
    data = load(host, runs, window, {})
    if not data:
        sys.exit("Nothing to plot.")
    fig = plt.figure()
    draw(fig, runs, data, max_iter, window)
    fig.savefig(out, dpi=150)
    print(out)
    if show and sys.platform == "darwin":
        subprocess.run(["open", str(out)])


def watch(host, wanted, out, max_iter, window, show, every):
    """Redraw every ``every`` seconds, in a window unless ``show`` is False, until it is closed or Ctrl-C."""
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["figure.raise_window"] = False  # do not take the focus on every redraw
    paths = [r["path"] for r in select(get_runs(host), wanted)]  # fixed now: numbers and names may shift later
    readers, fig = {}, plt.figure()
    print(f"Updating {out} every {every} s. {'Close the window or press' if show else 'Press'} Ctrl-C to stop.")
    try:
        while plt.fignum_exists(fig.number):
            try:
                by_path = {r["path"]: r for r in get_runs(host)}
                runs = [by_path[p] for p in paths if p in by_path]
                data = load(host, runs, window, readers)
                if data:
                    draw(fig, runs, data, max_iter, window, f", updated {time.strftime('%H:%M:%S')}")
                    fig.savefig(out, dpi=150)
                    if show:
                        fig.canvas.draw_idle()
                        plt.show(block=False)
            except ConnectionError as e:  # keep the last plot and try again
                print(f"{time.strftime('%H:%M:%S')} {e}")
            if show:
                fig.canvas.start_event_loop(every)
            else:
                time.sleep(every)
    except KeyboardInterrupt:
        print()


def task_of(run):
    """The task a run was trained with. Runs do not record it, but their folder and settings imply it."""
    experiment = run["path"].split("/")[-2]
    if m := re.fullmatch(r"dino_scs0009_(?:\d+j_)?(\d+)g", experiment):
        return f"Mjlab-Velocity-Flat-Dino-SCS0009-{m[1]}g"
    if experiment == "mixed_servo":
        return "Mjlab-Velocity-Flat-Mixed-Servo"
    if experiment == "fs9225m":
        return "Mjlab-Velocity-Flat-FS9225M"
    if experiment == "velocity":
        return f"Mjlab-Velocity-{'Flat' if run['terrain'] == 'plane' else 'Rough'}-MicroDuck"
    sys.exit(f"Do not know the task of '{experiment}' runs: pass --task.")


def play(host, wanted, iteration, task, num_envs, viewer, shoves):
    run = select(get_runs(host), [wanted])[0]
    if not run["its"]:
        sys.exit(f"{run['name']} has no checkpoint yet.")
    iteration = run["last"] if iteration is None else iteration
    if iteration not in run["its"]:
        sys.exit(f"{run['name']} has no checkpoint {iteration}. It has: {', '.join(map(str, run['its']))}")
    task = task or task_of(run)
    file = fetch(host, run, f"model_{iteration}.pt") / f"model_{iteration}.pt"
    print(f"{run['name']}, iteration {iteration}: {run['what']}, {task}")
    python = Path(sys.executable)
    if viewer == "native" and sys.platform == "darwin":  # the native viewer needs mjpython on macOS
        python = Path(sys.prefix) / "bin" / "mjpython"
        lib = f"libpython{sys.version_info.major}.{sys.version_info.minor}.dylib"
        if not (Path(sys.prefix) / lib).exists():
            sys.exit(f"mjpython needs {lib}. Run once:\n  ln -s {sys.base_prefix}/lib/{lib} {sys.prefix}/{lib}\n"
                     "or use --viewer viser.")
    job = dict(task=task, file=str(file), frozen=run["frozen"], servo=run["servo"],
               num_envs=num_envs, viewer=viewer, shoves=shoves)
    sys.exit(subprocess.run([python, __file__, "_view", json.dumps(job)], cwd=REPO).returncode)


def view(job):
    """Runs in its own process (mjpython on macOS): mjlab's play, with the run's own locked joints."""
    import mjlab.tasks  # noqa: F401  (fills the registry)
    from mjlab.scripts.play import PlayConfig, run_play
    from mjlab.tasks import registry

    if job["task"] not in registry.list_tasks():
        sys.exit(f"This branch has no task {job['task']}. Check out the branch the run was trained on.")
    entry = registry._REGISTRY[job["task"]]
    act = entry.play_env_cfg.scene.entities["robot"].articulation.actuators[0]
    servo = Path(act.json_path).stem.split("_")[0] if getattr(act, "json_path", None) else act.motor_name
    if servo != job["servo"]:
        sys.exit(f"The run used {job['servo']} servos, but {job['task']} has {servo} here. Check out its branch.")
    dist = entry.rl_cfg.actor.distribution_cfg
    if "frozen" in dist:
        dist["frozen"] = tuple(job["frozen"])
    elif job["frozen"]:
        sys.exit("The run has locked joints, which this branch does not support. Check out its branch.")
    if not job["shoves"]:
        entry.play_env_cfg.events.pop("push_robot", None)
    run_play(job["task"], PlayConfig(checkpoint_file=job["file"], num_envs=job["num_envs"], viewer=job["viewer"]))


def git(*args):
    r = subprocess.run(["git", *args], cwd=REPO, text=True, capture_output=True)
    return r.stdout.strip() if r.returncode == 0 else None


def pushed_commit(branch):
    """(branch, commit) to train: what is on the fork. Refuses when this checkout has something newer."""
    current = git("branch", "--show-current")
    branch = branch or current
    if not branch:
        sys.exit("Not on a branch: pass --branch.")
    if branch == current and (dirty := git("status", "--porcelain", "--untracked-files=no")):
        sys.exit(f"Uncommitted changes would not be trained. Commit and push them first:\n{dirty}")
    url_name = git("config", f"branch.{branch}.remote") or "fork"
    line = git("ls-remote", "--heads", url_name, f"refs/heads/{branch}")
    if not line:
        sys.exit(f"{branch} is not on {url_name}. Push it first: git push -u {url_name} {branch}")
    sha = line.split()[0]
    if (local := git("rev-parse", "--verify", "-q", f"refs/heads/{branch}")) and local != sha:
        sys.exit(f"{branch} here ({local[:8]}) and on {url_name} ({sha[:8]}) differ. Push or pull first.")
    return branch, sha


def confirm(question, yes):
    if yes:
        return
    if not sys.stdin.isatty():
        sys.exit("Not asking without a terminal: pass --yes.")
    if input(f"{question} [y/N] ").strip().lower() != "y":
        sys.exit("Nothing done.")


def train(host, task, branch, envs, iters, smoke, yes, extra):
    branch, sha = pushed_commit(branch)
    env = {k: v for k, v in os.environ.items() if k.startswith("MICRODUCK_") and k != "MICRODUCK_TRAIN_HOST"}
    env["WANDB_MODE"] = os.environ.get("WANDB_MODE", "offline")  # without a login, wandb would wait for an answer
    where = f"/tmp/thinker_smoke_{sha[:8]}"
    env |= {"CODE": REMOTE_CODE, "MAX": MAX_RUNS, "MIB": GPU_MIB_PER_RUN}
    if remote(host, REMOTE_PREPARE, *extra, BRANCH=branch, SHA=sha, TASK=task, SMOKE=where if smoke else "", **env).returncode:
        sys.exit(1)
    print(f"\n  task    {task}\n  branch  {branch} ({sha[:8]})")
    if smoke:
        x = get_runs(host, where)[-1]
        print(f"  robot   {x['what']}\n  random. {'on' if x['dr'] else 'OFF'}, shoves {'on' if x['shoves'] else 'off'}"
              f"\n  saved   {x['path'].split('/')[-2]}/<date>_{x['name'].split('_', 2)[2]}")
    print(f"  size    {envs} envs, {iters} iterations")
    for name, value in ({k: v for k, v in env.items() if k.startswith("MICRODUCK_")} | ({"extra": shlex.join(extra)} if extra else {})).items():
        print(f"  {name}  {value}")
    confirm("\nStart?", yes)
    flags = [task, *extra, "--env.scene.num-envs", str(envs), "--agent.max-iterations", str(iters)]
    sys.exit(remote(host, REMOTE_START, *flags, BRANCH=branch, SHA=sha, **env).returncode)


def status(host):
    r = remote(host, REMOTE_STATUS, capture=True)
    if r.returncode:
        raise ConnectionError(r.stderr.strip() or r.stdout.strip())
    gpu, *training = r.stdout.strip().splitlines()
    print(gpu)
    if not training:
        return print("Nothing is training.")
    active = [x for x in get_runs(host) if x["active"]]
    for run in active:
        print(f"\nRun {run['n']}: {run['name']} ({run['what']}, {run['envs']} envs)\n  {progress(host, run)}")
    if len(active) < len(training):
        print("\nStill starting up, or a smoke test:", *training, sep="\n  ")


def progress(host, run):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    acc = EventAccumulator(str(fetch(host, run)), size_guidance={"scalars": 0})
    acc.Reload()
    if "Train/mean_reward" not in acc.Tags()["scalars"]:
        return "No finished iteration yet."
    e = acc.Scalars("Train/mean_reward")[-100:]
    it, total = e[-1].step, run["max_iter"]
    line = f"Iteration {it} of {total}, last checkpoint {run['last']}"
    if len(e) > 1 and total:
        pace = (e[-1].wall_time - e[0].wall_time) / max(e[-1].step - e[0].step, 1)
        line += f", {pace:.1f} s each, done around {time.strftime('%a %H:%M', time.localtime(e[-1].wall_time + pace * (total - it)))}"
    return line


def stop(host, wanted, yes):
    active = [x for x in get_runs(host) if x["active"]]
    if not active:
        sys.exit("Nothing is training.")
    if wanted:
        active = select(active, [wanted])
    if len(active) > 1:
        sys.exit("Which one? " + ", ".join(f"{x['n']} ({x['name']})" for x in active))
    run = active[0]
    print(f"Run {run['n']}: {run['name']} ({run['what']}). Only its last saved checkpoint ({run['last']}) is kept.")
    confirm("Stop it?", yes)
    sys.exit(remote(host, REMOTE_STOP, PID=run["pid"]).returncode)


def logs(host, wanted, lines, follow):
    run = select(get_runs(host), [wanted])[0]["path"] if wanted else ""
    sys.exit(remote(host, REMOTE_LOGS, RUN=run, LINES_=lines, FOLLOW="-f" if follow else "").returncode)


def main():
    if sys.argv[1:2] == ["_view"]:
        return view(json.loads(sys.argv[2]))
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default=os.environ.get("MICRODUCK_TRAIN_HOST", "thinker"))
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="list the runs")
    q = sub.add_parser("plot", help="plot one or more runs")
    q.add_argument("runs", nargs="+", help="number from `list`, or a unique part of the run's path")
    q.add_argument("--out", type=Path, help="default: logs/thinker/plots/<time>.png")
    q.add_argument("--max-iter", type=int, help="cut the x axis, to compare runs of different length")
    q.add_argument("--window", type=int, default=15, help="iterations to average over")
    q.add_argument("--no-open", action="store_true", help="only write the image, open nothing")
    q.add_argument("--watch", nargs="?", type=int, const=30, metavar="SECONDS", help="keep redrawing (default: every 30 s)")
    v = sub.add_parser("play", help="fetch a checkpoint and open it in the viewer")
    v.add_argument("run", help="number from `list`, or a unique part of the run's path")
    v.add_argument("--iter", type=int, help="checkpoint iteration (default: the newest)")
    v.add_argument("--num-envs", type=int, default=1, help="robots to show")
    v.add_argument("--viewer", choices=("native", "viser"), default="native", help="viser: in the browser")
    v.add_argument("--no-shoves", action="store_true", help="do not push the robot around")
    v.add_argument("--task", help="only for runs whose task cannot be worked out")
    t = sub.add_parser("train", help="start a training run")
    t.add_argument("task")
    t.add_argument("--branch", help="default: the branch you are on")
    t.add_argument("--envs", type=int, default=4096)
    t.add_argument("--iters", type=int, default=3000)
    t.add_argument("--no-smoke", action="store_true", help="skip the 5-iteration test")
    t.add_argument("--yes", action="store_true", help="do not ask")
    sub.add_parser("status", help="what is training, and how far it is")
    t = sub.add_parser("stop", help="stop a training run")
    t.add_argument("run", nargs="?", help="number or part of the name; needed when two are training")
    t.add_argument("--yes", action="store_true", help="do not ask")
    t = sub.add_parser("logs", help="output of a run started with `train`")
    t.add_argument("run", nargs="?", help="number or part of the name; default: the last one started")
    t.add_argument("-f", "--follow", action="store_true")
    t.add_argument("-n", type=int, default=40, help="lines to show")
    argv = sys.argv[1:]
    cut = argv.index("--") if "--" in argv else len(argv)
    a, extra = p.parse_args(argv[:cut]), argv[cut + 1:]
    if extra and a.cmd != "train":
        p.error("flags after -- are only for train")
    try:
        if a.cmd == "list":
            return print_runs(get_runs(a.host))
        if a.cmd == "train":
            return train(a.host, a.task, a.branch, a.envs, a.iters, not a.no_smoke, a.yes, extra)
        if a.cmd == "status":
            return status(a.host)
        if a.cmd == "stop":
            return stop(a.host, a.run, a.yes)
        if a.cmd == "logs":
            return logs(a.host, a.run, a.n, a.follow)
        if a.cmd == "play":
            return play(a.host, a.run, a.iter, a.task, a.num_envs, a.viewer, not a.no_shoves)
        if a.watch is not None and a.watch < 5:
            p.error("--watch must be at least 5 seconds")
        out = a.out or CACHE / "plots" / f"{time.strftime('%Y-%m-%d_%H-%M-%S')}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        args = (a.host, a.runs, out, a.max_iter, a.window, not a.no_open)
        watch(*args, a.watch) if a.watch else plot(*args)
    except ConnectionError as e:
        sys.exit(f"{e}\nSet MICRODUCK_TRAIN_HOST or --host.")


if __name__ == "__main__":
    main()
