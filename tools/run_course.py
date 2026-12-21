"""Run one experiment from the course's local train.ipynb code cell.

The upstream notebook is an input, not copied into this repository.
Use a GPU environment with the validated packages from the README.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

NAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,80}\Z")


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected one occurrence of {old!r}; check notebook revision")
    return source.replace(old, new, 1)


def training_cell(notebook):
    cells = [
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell.get("cell_type") == "code"
    ]
    signature = ('ENV_NAME = "PandaPickCube"', "runner.learn(", "NUM_ENVS = 4096")
    candidates = [s for s in cells if all(t in s for t in signature)]
    if len(candidates) != 1:
        raise ValueError("Expected exactly one PandaPickCube training cell")
    return candidates[0]


def configure(source, name, envs, iters, seed, reward, lr_factor):
    for key, old, value in (
        ("NUM_ENVS", "4096", envs), ("MAX_ITERS", "1001", iters),
        ("SEED", "1", seed), ("EXP_NAME", "None", repr(name)),
    ):
        source, n = re.subn(
            rf"(?m)^{key} = {old}(?=\s*(?:#|$))",
            lambda m: f"{key} = {value}", source
        )
        if n != 1:
            raise ValueError(f"Unexpected definition of {key}")
    if reward:
        key, value = reward
        if not key.isidentifier():
            raise ValueError("Invalid reward attribute")
        needle = "env_cfg = registry.get_default_config(ENV_NAME)"
        source = replace_once(source, needle, needle + f"\nassert {key!r} in env_cfg.reward_config.scales\nenv_cfg.reward_config.scales[{key!r}] = {value!r}")
    if lr_factor != 1:
        needle = 'cfg_dict = build_runner_cfg(raw_env.observation_size)'
        source = replace_once(source, needle, needle + f'\ncfg_dict["algorithm"]["learning_rate"] *= {lr_factor!r}')
    compile(source, "<PandaPickCube training cell>", "exec")
    return source


def main():
    import math
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--notebook", required=True, type=Path)
    p.add_argument("--workdir", required=True, type=Path)
    p.add_argument("--name", required=True)
    p.add_argument("--envs", type=int, default=4096)
    p.add_argument("--iters", type=int, default=1001)
    p.add_argument("--seed", type=int, default=1)
    kind = p.add_mutually_exclusive_group()
    kind.add_argument("--reward", nargs=2, metavar=("KEY", "VALUE"))
    kind.add_argument("--lr-factor", type=float, default=1)
    p.add_argument("--check-only", action="store_true", help="Validate the input and transformations, without training")
    a = p.parse_args()
    if not NAME.fullmatch(a.name) or not (a.envs > 0 and a.iters > 0 and 0 <= a.seed < 2**32):
        p.error("Invalid run name, environments, iterations or seed")
    reward = (a.reward[0], float(a.reward[1])) if a.reward else None
    if not math.isfinite(a.lr_factor) or a.lr_factor <= 0 or (reward and not math.isfinite(reward[1])):
        p.error("Overrides must be finite; LR factor must be positive")
    raw = a.notebook.read_bytes()
    source = configure(training_cell(json.loads(raw)), a.name, a.envs, a.iters, a.seed, reward, a.lr_factor)
    meta = dict(name=a.name, num_envs=a.envs, max_iters=a.iters, seed=a.seed,
                reward=reward, initial_lr_factor=a.lr_factor,
                notebook_sha256=hashlib.sha256(raw).hexdigest())
    print(json.dumps(meta, ensure_ascii=False), flush=True)
    if a.check_only:
        return 0
    root = a.workdir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if (root / "logs" / a.name).exists():
        p.error("A training output already exists; preserve it and use a new name")
    log = root / f"{a.name}.stdout.log"
    env = os.environ.copy()
    env.setdefault("MUJOCO_GL", "egl")
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    started = time.monotonic()
    with log.open("x", encoding="utf-8") as out:
        ret = subprocess.run([sys.executable, "-u", "-c", source], cwd=root,
                             env=env, stdout=out, stderr=subprocess.STDOUT)
    meta.update(exit_code=ret.returncode, elapsed_seconds=round(time.monotonic()-started, 3))
    with (root / f"{a.name}.run.json").open("x", encoding="utf-8") as out:
        json.dump(meta, out, ensure_ascii=False, indent=2)
    print(f"exit={ret.returncode}; log={log}", flush=True)
    return ret.returncode


if __name__ == "__main__":
    raise SystemExit(main())
