"""Compare full policy inputs per second for the same generated worlds and wait actions."""

import argparse
import json
import statistics
import time

import numpy as np

from embodied_ai.fast_env import FastVecEnv
from embodied_ai.native_rollouts import NativeRollouts
from embodied_ai.observation_encoder import ObservationEncoder, discrete_action_mask
from embodied_ai.schemas import ActionRequest


def trial(n, ticks, native):
    enc = ObservationEncoder()
    slots = np.full(n, 5, dtype=np.int64)
    actions = [ActionRequest(type="wait")] * n
    with NativeRollouts(n) if native else FastVecEnv(n) as env:
        if native:
            env.reset([(i, []) for i in range(n)])
        else:
            env.reset_all()
        reward = 0
        completed = 0
        for tick in range(ticks + 5):
            if tick == 5:
                start = time.perf_counter()
            if native:
                env.step_async(slots)
                out = env.step_wait()
                reward += out.rewards.sum()
                completed += (out.terminated | out.truncated).sum()
                env.reset_done()
            else:
                obs, rewards, term, trunc, _ = env.step_all(actions)
                reward += rewards.sum()
                completed += (term | trunc).sum()
                np.stack([enc.encode(o) for o in obs])
                np.stack([discrete_action_mask(o) for o in obs])
        return n * ticks / (time.perf_counter() - start), (int(reward), int(completed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ticks", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.ticks, args.repeats) < 1:
        parser.error("ticks and repeats must be positive")
    for n in (1, 8, 16, 32, 64, 128):
        rows = [(trial(n, args.ticks, False), trial(n, args.ticks, True)) for _ in range(args.repeats)]
        if not all(a[1] == b[1] for a, b in rows):
            raise RuntimeError("inconsistent rewards or completion counts")
        old, new = [statistics.median(pair[i][0] for pair in rows) for i in (0, 1)]
        print(json.dumps(dict(envs=n, json_hz=round(old), array_hz=round(new), speedup=round(new / old, 2))), flush=True)


if __name__ == "__main__":
    main()
