"""Versioned experiment configuration schemas, CLI override parsing, and snapshotting."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ObservationMode = Literal["minimal", "normal", "rich", "oracle", "noisy", "directional_fov", "delayed"]
AlgorithmName = Literal["tabular_q", "mlp_q", "dueling_dqn", "masked_ppo"]


class TrainingExperimentConfig(BaseModel):
    """Canonical versioned configuration for RL training and evaluation runs."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    config_version: Literal[1] = 1
    experiment_name: str = Field(default="default", min_length=1, max_length=128)
    algorithm: AlgorithmName = "tabular_q"
    observation_mode: ObservationMode = "normal"
    seed_start: int = Field(default=0, ge=0)
    policy_seed: int = Field(default=0, ge=0)
    episodes: int = Field(default=20, ge=1)
    max_steps: int = Field(default=128, ge=1)
    learning_rate: float = Field(default=0.2, gt=0.0, le=1.0)
    discount: float = Field(default=0.95, ge=0.0, le=1.0)
    epsilon_start: float = Field(default=0.2, ge=0.0, le=1.0)
    epsilon_end: float = Field(default=0.05, ge=0.0, le=1.0)
    epsilon_decay_steps: int = Field(default=1000, ge=1)
    # Encoder, SLAM memory & function-approximation settings
    grid_radius: int = Field(default=3, ge=1, le=16)
    num_frames: int = Field(default=1, ge=1, le=16)
    use_slam_memory: bool = False
    slam_radius: int = Field(default=5, ge=1, le=16)
    hidden_dim: int = Field(default=64, ge=8, le=1024)
    replay_capacity: int = Field(default=4096, ge=16)
    batch_size: int = Field(default=32, ge=1)
    warmup_steps: int = Field(default=32, ge=0)
    target_update_tau: float = Field(default=0.05, gt=0.0, le=1.0)
    max_grad_norm: float = Field(default=1.0, gt=0.0)
    reward_scale: float = Field(default=1.0, gt=0.0)
    reward_clip: float | None = Field(default=None, gt=0.0)
    intrinsic_reward_coef: float = Field(default=0.0, ge=0.0)
    # Double/Dueling DQN + PER + n-step + NoisyNet settings
    double_dqn: bool = True
    dueling: bool = True
    noisy_net: bool = False
    n_step: int = Field(default=1, ge=1, le=10)
    per_alpha: float = Field(default=0.6, ge=0.0, le=1.0)
    per_beta_start: float = Field(default=0.4, ge=0.0, le=1.0)
    per_beta_end: float = Field(default=1.0, ge=0.0, le=1.0)
    # Masked-Action PPO settings
    gae_lambda: float = Field(default=0.95, ge=0.0, le=1.0)
    clip_eps: float = Field(default=0.2, gt=0.0, lt=1.0)
    value_coef: float = Field(default=0.5, ge=0.0)
    entropy_coef: float = Field(default=0.01, ge=0.0)
    rollout_steps: int = Field(default=128, ge=1)
    update_epochs: int = Field(default=4, ge=1)
    minibatch_size: int = Field(default=32, ge=1)
    generator_config_path: str | None = None

    @model_validator(mode="after")
    def validate_schedule_and_batch(self) -> TrainingExperimentConfig:
        if self.epsilon_end > self.epsilon_start:
            raise ValueError("epsilon_end cannot exceed epsilon_start")
        if self.batch_size > self.replay_capacity:
            raise ValueError("batch_size cannot exceed replay_capacity")
        if self.per_beta_start > self.per_beta_end:
            raise ValueError("per_beta_start cannot exceed per_beta_end")
        return self

    def fingerprint(self) -> str:
        encoded = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return "sha256:" + hashlib.sha256(encoded).hexdigest()


def parse_override_value(raw: str) -> Any:
    """Parse a CLI ``key=value`` override string into a typed JSON value."""
    lowered = raw.strip().lower()
    if lowered == "null" or lowered == "none":
        return None
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def load_training_config(
    path: Path | None = None,
    overrides: list[str] | None = None,
) -> TrainingExperimentConfig:
    """Load a TrainingExperimentConfig from JSON (or defaults) and apply CLI overrides."""
    payload: dict[str, Any] = {}
    if path is not None:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError("experiment config file must contain a JSON object")
        payload = dict(loaded)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"invalid override {item!r}; expected key=value")
        key, raw_value = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"invalid override {item!r}; empty key")
        payload[key] = parse_override_value(raw_value)
    return TrainingExperimentConfig.model_validate(payload)


def snapshot_training_config(config: TrainingExperimentConfig, output_dir: Path, filename: str = "config.snapshot.json") -> Path:
    """Persist an immutable config snapshot with its SHA-256 fingerprint."""
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / filename
    body = config.model_dump(mode="json") | {"fingerprint": config.fingerprint()}
    target.write_text(json.dumps(body, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return target
