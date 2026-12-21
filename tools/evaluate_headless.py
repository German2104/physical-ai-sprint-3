"""Evaluate a trained policy without a graphical viewer on a local CPU."""
import argparse
import json
import jax
import numpy as np
import torch
from mujoco_playground import registry
from config import ENV_NAME
from device_utils import apply_mjx_overrides_to_playground_cfg
from inference import build_runner, rollout_single_episode

parser = argparse.ArgumentParser()
parser.add_argument("checkpoint")
parser.add_argument("--episodes", type=int, default=10)
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()
torch.manual_seed(args.seed)
runner = build_runner(args.checkpoint, "cpu")
policy = runner.get_inference_policy(device="cpu")
cfg = registry.get_default_config(ENV_NAME)
apply_mjx_overrides_to_playground_cfg(cfg)
env = registry.load(ENV_NAME, config=cfg)
reset, step = jax.jit(env.reset), jax.jit(env.step)
rows = []
for index in range(args.episodes):
    _, reward, grasp, success, distance = rollout_single_episode(
        env, policy, jax.random.PRNGKey(args.seed + index), cfg.episode_length,
        isinstance(env.observation_size, dict), reset, step,
    )
    row = {"episode": index + 1, "reward": reward, "grasp": bool(grasp),
           "success": bool(success), "final_distance": distance}
    rows.append(row)
    print(json.dumps(row), flush=True)
print(json.dumps({"mean_reward": float(np.mean([x["reward"] for x in rows])),
                  "grasps": sum(x["grasp"] for x in rows),
                  "successes": sum(x["success"] for x in rows),
                  "episodes": len(rows)}), flush=True)
