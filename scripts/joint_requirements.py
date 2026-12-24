"""Torque and speed each leg joint needs while following slow commands, to choose servos per joint.

    uv run scripts/joint_requirements.py model_2000.pt [--task TASK] [--shoves]

CPU, about a minute. The policy must have been trained with this checkout's active joints.
Two gaits of the same robot can differ by 2x, so compare several policies before buying anything.
"""

import argparse
from dataclasses import asdict

import torch

import mjlab.tasks  # noqa: F401  (registers the tasks)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab_microduck import layout

# vx, vy (m/s), yaw rate (rad/s)
COMMANDS = {
    "stand": (0, 0, 0), "forward 0.1": (0.1, 0, 0), "forward 0.2": (0.2, 0, 0), "back 0.2": (-0.2, 0, 0),
    "left 0.15": (0, 0.15, 0), "right 0.15": (0, -0.15, 0), "turn left": (0, 0, 0.5), "turn right": (0, 0, -0.5),
}  # fmt: skip
PER_COMMAND, SETTLE, STEPS = 12, 50, 400


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint")
    p.add_argument("--task", default="Mjlab-Velocity-Flat-MicroDuck")
    p.add_argument("--shoves", action="store_true", help="keep the training shoves")
    a = p.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(2)

    cfg, agent = load_env_cfg(a.task), load_rl_cfg(a.task)
    cfg.scene.num_envs = n = PER_COMMAND * len(COMMANDS)
    cfg.curriculum = {}
    if not a.shoves:
        cfg.events.pop("push_robot", None)
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cpu"), clip_actions=agent.clip_actions)
    sim = env.unwrapped
    data = sim.scene["robot"].data
    runner = load_runner_cls(a.task)(env, asdict(agent), device="cpu")
    runner.load(a.checkpoint, load_cfg={"actor": True}, strict=True, map_location="cpu")
    policy = runner.get_inference_policy(device="cpu")

    command = torch.tensor(list(COMMANDS.values()), dtype=torch.float).repeat_interleave(PER_COMMAND, 0)
    twist = sim.command_manager.get_term("twist")

    def hold():
        twist.vel_command_b[:] = command

    twist._update_command = hold
    hold()
    sim.observation_manager.compute()
    obs = env.get_observations()
    ids = [sim.scene["robot"].joint_names.index(j) for j in layout.JOINT_NAMES]
    torque, speed, falls = [], [], 0
    with torch.no_grad():
        for i in range(SETTLE + STEPS):
            obs, _, done, extra = env.step(policy(obs))
            falls += int((done.bool() & ~extra["time_outs"].bool()).sum())
            if i >= SETTLE:
                torque.append(data.actuator_force.abs().clone())
                speed.append(data.joint_vel[:, ids].abs().clone())
    # (command, sample, joint)
    torque, speed = (
        torch.stack(x, 1).reshape(len(COMMANDS), PER_COMMAND * STEPS, -1) for x in (torque, speed)
    )

    print(f"{a.checkpoint}: {falls} falls, {n} robots. RMS torque is what heats a servo; p99 is its peak load.")
    print(f"{'joint':10s} {'standing':>9s} {'worst RMS':>10s} {'p99':>6s} N·m {'p99 speed':>10s} rad/s   worst command")
    for name in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle"):
        j = [layout.JOINT_NAMES.index(f"{side}_{name}") for side in ("left", "right")]
        t, v = torque[..., j].flatten(1), speed[..., j].flatten(1)
        rms = t.square().mean(1).sqrt()
        k = int(rms.argmax())

        def p99(x):
            return x.kthvalue(int(0.99 * x.numel())).values.item()

        print(f"{name:10s} {rms[0]:9.3f} {rms[k]:10.3f} {max(map(p99, t)):6.3f}     {max(map(p99, v)):10.1f}         {list(COMMANDS)[k]}")


if __name__ == "__main__":
    main()
