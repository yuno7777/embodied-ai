"""Compare equal-size native CPU and CUDA training runs on the current host."""

import argparse
import json
import statistics

from embodied_ai.train_native import TrainConfig, _torch, train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--steps", type=int, default=65536)
    args = parser.parse_args()
    if args.repeats < 1 or args.steps < 4096 or args.steps % 4096:
        parser.error("use positive repeats and a positive multiple of 4096 steps")
    torch = _torch()
    if not torch.cuda.is_available():
        parser.error("CUDA unavailable. Install a CUDA PyTorch build on the GPU host.")
    torch.set_num_threads(1)
    rows = []
    for algorithm in ("dqn", "ppo"):
        for device, amp in (("cpu", "none"), ("cuda", "none"), ("cuda", "auto")):
            cfg = TrainConfig(algorithm=algorithm, device=device, amp=amp, batch=128, envs=128)
            train(cfg, 4096)
            runs = [train(cfg, args.steps) for _ in range(args.repeats)]
            rows.append(dict(median_steps_per_sec=statistics.median(r["steps_per_sec"] for r in runs), runs=runs))
    print(json.dumps(dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda, results=rows), indent=2))


if __name__ == "__main__":
    main()
