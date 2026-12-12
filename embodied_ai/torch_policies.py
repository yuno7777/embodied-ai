"""Optional GPU/CPU PyTorch spatial-recurrent PPO policy with AMP (bf16/fp16) & GradScaler.

Install optional dependency with: `pip install -e ".[ml]"`
"""
from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .observation_encoder import NUM_DISCRETE_ACTIONS, NUM_GRID_CHANNELS, NUM_SCALAR_FEATURES


def has_torch() -> bool:
    """Return True if PyTorch is installed in the current environment."""
    return importlib.util.find_spec("torch") is not None


@dataclass(frozen=True)
class CNNGRUPPOConfig:
    """Configuration for spatial CNN + GRU Actor-Critic with mixed precision (AMP)."""

    grid_channels: int = NUM_GRID_CHANNELS
    grid_size: int = 7
    scalar_dim: int = NUM_SCALAR_FEATURES
    num_actions: int = NUM_DISCRETE_ACTIONS
    hidden_dim: int = 128
    learning_rate: float = 3e-4
    max_grad_norm: float = 0.5
    amp_dtype: str = "bf16"  # "none" | "bf16" | "fp16"
    device: str = "auto"
    predict_dynamics: bool = False


def build_cnn_gru_ppo(config: CNNGRUPPOConfig) -> Any:
    """Instantiate a PyTorch CNN+GRU Actor-Critic policy with AMP support.

    Raises RuntimeError with install instructions when PyTorch is not installed.
    """
    try:
        import torch  # type: ignore[import-not-found]
        import torch.nn as nn  # type: ignore[import-not-found]
    except ImportError as error:
        raise RuntimeError("PyTorch is required for CNNGRUPPOPolicy; install via `pip install -e \".[ml]\"`") from error

    class CNNGRUPPONet(nn.Module):
        def __init__(self, cfg: CNNGRUPPOConfig) -> None:
            super().__init__()
            self.cfg = cfg
            self.conv = nn.Sequential(
                nn.Conv2d(cfg.grid_channels, 16, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Conv2d(16, 32, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Flatten(),
            )
            conv_out = 32 * cfg.grid_size * cfg.grid_size
            self.fc = nn.Sequential(nn.Linear(conv_out + cfg.scalar_dim, cfg.hidden_dim), nn.ReLU())
            self.gru = nn.GRU(cfg.hidden_dim, cfg.hidden_dim, batch_first=True)
            self.pi_head = nn.Linear(cfg.hidden_dim, cfg.num_actions)
            self.v_head = nn.Linear(cfg.hidden_dim, 1)
            if cfg.predict_dynamics:
                # For each candidate action predict reward and successor legal-action logits.
                self.dynamics = nn.Linear(cfg.hidden_dim, cfg.num_actions * (1 + cfg.num_actions))

        def forward(
            self, grid: Any, scalars: Any, hidden: Any | None = None, action_mask: Any | None = None
        ) -> tuple[Any, Any, Any]:
            logits, values, next_hidden, _ = self.predict(grid, scalars, hidden, action_mask)
            return logits, values, next_hidden

        def predict(
            self,
            grid: Any,
            scalars: Any,
            hidden: Any | None = None,
            action_mask: Any | None = None,
        ) -> tuple[Any, Any, Any, Any]:
            # grid: (B, T, C, H, W), scalars: (B, T, S)
            bsz, seq = grid.shape[:2]
            feat = self.conv(grid.reshape(bsz * seq, *grid.shape[2:]))
            fused = self.fc(torch.cat([feat, scalars.reshape(bsz * seq, -1)], dim=-1)).reshape(bsz, seq, -1)
            out, next_hidden = self.gru(fused, hidden)
            logits = self.pi_head(out)
            if action_mask is not None:
                logits = logits.float().masked_fill(action_mask <= 0.5, -1e9)
            values = self.v_head(out).squeeze(-1)
            predictions = None
            if self.cfg.predict_dynamics:
                predictions = self.dynamics(out).reshape(bsz, seq, self.cfg.num_actions, 1 + self.cfg.num_actions)
            return logits, values, next_hidden, predictions

    device = torch.device("cuda" if (config.device == "auto" and torch.cuda.is_available()) else ("cpu" if config.device == "auto" else config.device))
    model = CNNGRUPPONet(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    use_amp = device.type == "cuda" and config.amp_dtype in {"bf16", "fp16"}
    amp_torch_dtype = torch.bfloat16 if config.amp_dtype == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and config.amp_dtype == "fp16"))

    class TorchPolicyBundle:
        name = "cnn_gru_ppo"

        def __init__(self) -> None:
            self.config = config
            self.device = device
            self.model = model
            self.optimizer = optimizer
            self.scaler = scaler
            self.use_amp = use_amp
            self.amp_dtype = amp_torch_dtype

        def save(self, path: Path) -> Path:
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "config": config.__dict__,
                    "model_state": self.model.state_dict(),
                    "optimizer_state": self.optimizer.state_dict(),
                    "scaler_state": self.scaler.state_dict(),
                    "torch_rng": torch.get_rng_state(),
                    "numpy_rng": np.random.get_state(),
                },
                path,
            )
            return path

    return TorchPolicyBundle()


def load_cnn_gru_ppo(path: Path, *, device: str = "auto") -> Any:
    """Restore a saved CNN+GRU PPO policy bundle (weights, optimizer, scaler, RNG state)."""
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError as error:
        raise RuntimeError('PyTorch is required for load_cnn_gru_ppo; install via `pip install -e ".[ml]"`') from error
    payload = torch.load(path, map_location="cpu", weights_only=False)
    cfg_dict = dict(payload["config"])
    if device != "auto":
        cfg_dict["device"] = device
    bundle = build_cnn_gru_ppo(CNNGRUPPOConfig(**cfg_dict))
    bundle.model.load_state_dict(payload["model_state"])
    bundle.optimizer.load_state_dict(payload["optimizer_state"])
    if "scaler_state" in payload:
        bundle.scaler.load_state_dict(payload["scaler_state"])
    if "torch_rng" in payload:
        torch.set_rng_state(payload["torch_rng"])
    if "numpy_rng" in payload:
        np.random.set_state(payload["numpy_rng"])
    return bundle


def train_cnn_gru_ppo(
    env_factory: Any,
    bundle: Any,
    seeds: list[int],
    *,
    max_steps: int = 64,
    discount: float = 0.95,
    clip_eps: float = 0.2,
    update_epochs: int = 1,
    on_episode: Any = None,
) -> dict[str, float]:
    """Full PyTorch truncated-BPTT PPO trainer with AMP (bf16/fp16) & VRAM telemetry.

    Consumes DictSpatialObsConversion (``grid``, ``scalars``, ``action_mask``)
    through ``EmbodiedMazeEnv``. Raises RuntimeError if PyTorch is not installed.
    """
    try:
        import torch  # type: ignore[import-not-found]
        import torch.nn.functional as F  # type: ignore[import-not-found]
    except ImportError as error:
        raise RuntimeError('PyTorch is required for train_cnn_gru_ppo; install via `pip install -e ".[ml]"`') from error

    if update_epochs < 1:
        raise ValueError("update_epochs must be positive")
    model = bundle.model
    optimizer = bundle.optimizer
    scaler = bundle.scaler
    device = bundle.device
    total_steps = 0
    losses: list[float] = []

    with env_factory() as env:
        for seed in seeds:
            obs_dict, _ = env.reset(seed=seed)
            hidden = None
            grids, scalars_l, masks_l, acts_l, logps_l, rews_l, vals_l = [], [], [], [], [], [], []

            for _ in range(max_steps):
                g_t = torch.as_tensor(obs_dict["grid"], dtype=torch.float32, device=device)[None, None]
                s_t = torch.as_tensor(obs_dict["scalars"], dtype=torch.float32, device=device)[None, None]
                m_t = torch.as_tensor(obs_dict["action_mask"], dtype=torch.float32, device=device)[None, None]
                with torch.no_grad(), torch.amp.autocast(device.type, dtype=bundle.amp_dtype, enabled=bundle.use_amp):
                    logits, val, hidden = model(g_t, s_t, hidden, m_t)
                    dist = torch.distributions.Categorical(logits=logits[0, 0])
                    act = dist.sample()
                    logp = dist.log_prob(act)
                next_obs, rew, term, trunc, step_info = env.step({"action": int(act.item())})
                grids.append(obs_dict["grid"])
                scalars_l.append(obs_dict["scalars"])
                masks_l.append(obs_dict["action_mask"])
                acts_l.append(int(act.item()))
                logps_l.append(float(logp.item()))
                rews_l.append(float(rew))
                vals_l.append(float(val[0, 0].item()))
                obs_dict = next_obs
                total_steps += 1
                if term or trunc:
                    break

            if not acts_l:
                continue
            returns: list[float] = []
            g_acc = 0.0
            for r in reversed(rews_l):
                g_acc = r + discount * g_acc
                returns.insert(0, g_acc)

            g_seq = torch.as_tensor(np.stack(grids), dtype=torch.float32, device=device)[None]
            s_seq = torch.as_tensor(np.stack(scalars_l), dtype=torch.float32, device=device)[None]
            m_seq = torch.as_tensor(np.stack(masks_l), dtype=torch.float32, device=device)[None]
            a_seq = torch.as_tensor(acts_l, dtype=torch.long, device=device)
            old_lp = torch.as_tensor(logps_l, dtype=torch.float32, device=device)
            ret_t = torch.as_tensor(returns, dtype=torch.float32, device=device)
            adv_t = ret_t - torch.as_tensor(vals_l, dtype=torch.float32, device=device)

            for _ in range(update_epochs):
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device.type, dtype=bundle.amp_dtype, enabled=bundle.use_amp):
                    logits_seq, val_seq, _ = model(g_seq, s_seq, None, m_seq)
                    dist_seq = torch.distributions.Categorical(logits=logits_seq[0])
                    new_lp = dist_seq.log_prob(a_seq)
                    ratio = torch.exp(new_lp - old_lp)
                    surr1 = ratio * adv_t
                    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t
                    loss = -torch.min(surr1, surr2).mean() + 0.5 * F.mse_loss(val_seq[0], ret_t) - 0.01 * dist_seq.entropy().mean()

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), bundle.config.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                losses.append(float(loss.item()))

            if on_episode is not None:
                reason = step_info.get("terminal_reason") if term or trunc else "step_limit"
                on_episode(total_steps, losses[-1], reason)

    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024 * 1024))
        if device.type == "cuda"
        else 0.0
    )
    return {
        "env_steps": float(total_steps),
        "mean_loss": float(np.mean(losses)) if losses else 0.0,
        "peak_vram_mb": round(peak_vram_mb, 2),
    }
