"""Experiment configuration: typed dataclasses loaded from YAML.

An experiment file has the sections ``task``, ``agent`` and ``train`` plus a
``name`` and a ``seed``. The agent section is merged on top of the frozen
hyperparameters in ``configs/agents/<algo>.yaml``, so experiment files only state
what differs. Unknown keys raise an error, which catches typos early.

Command-line overrides use dotted keys, e.g. ``agent.lr=1e-3 task.gamma=5``.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass
class TaskConfig:
    kind: str = "merton"
    market: str = "default_single_asset"
    market_kwargs: dict = field(default_factory=dict)
    gamma: float = 2.0
    horizon: float = 1.0
    n_steps: int = 12
    rho: float = 0.02  # consumption tasks only: subjective discount rate per year
    bequest: float = 1.0  # consumption tasks only: weight of the utility of terminal wealth
    max_leverage: float = 5.0
    init_log_wealth_spread: float = 0.0  # training only; evaluation always starts at w0


@dataclass
class AgentConfig:
    algo: str = "ppo"
    # networks
    hidden: list = field(default_factory=lambda: [64, 64])
    activation: str = "tanh"
    init_std: float = 0.3
    min_std: float = 0.01
    learn_std: bool = True
    normalize_obs: bool = True
    # optimization
    lr: float = 3e-4
    anneal_lr: bool = True
    batch_size: int = 4096  # episodes per iteration
    max_grad_norm: float = 0.5
    normalize_advantages: bool = True
    # critic / advantage estimation
    baseline: str = "value"  # REINFORCE only: none | batch_mean | value
    gae_lambda: float = 0.95
    vf_coef: float = 0.5
    ent_coef: float = 0.0
    # PPO only
    n_epochs: int = 10
    n_minibatches: int = 8
    clip_coef: float = 0.2


@dataclass
class TrainConfig:
    iterations: int = 500
    eval_every: int = 25
    eval_paths: int = 2**14
    final_eval_paths: int = 2**17
    eval_seed: int = 12345  # same for every run: algorithms are compared on identical shocks


@dataclass
class ExperimentConfig:
    name: str = "experiment"
    seed: int = 0
    task: TaskConfig = field(default_factory=TaskConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @classmethod
    def from_dict(cls, raw: dict) -> ExperimentConfig:
        raw = dict(raw)
        sections = {"task": TaskConfig, "agent": AgentConfig, "train": TrainConfig}
        kwargs = {key: _build(kind, raw.pop(key, {}) or {}) for key, kind in sections.items()}
        top = _build(_TopLevel, raw)
        return cls(name=top.name, seed=top.seed, **kwargs)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class _TopLevel:
    name: str = "experiment"
    seed: int = 0


def load_raw(path: str | Path) -> dict:
    """Read an experiment file, resolving an optional ``base: <relative path>`` key.

    The base file is loaded first and this file's values are merged on top of it.
    The base's ``sweep`` section is never inherited.
    """
    path = Path(path)
    with open(path) as fh:
        raw = yaml.safe_load(fh) or {}
    base = raw.pop("base", None)
    if base is None:
        return raw
    parent = load_raw(path.parent / base)
    parent.pop("sweep", None)
    return deep_merge(parent, raw)


def build_config(
    raw: dict, overrides: list[str] | None = None, presets_dir: str | Path | None = None
) -> ExperimentConfig:
    """Apply dotted overrides, merge the agent preset, and validate."""
    raw = apply_overrides(copy.deepcopy(raw), overrides or [])
    raw.pop("sweep", None)
    agent = raw.get("agent") or {}
    algo = agent.get("algo", AgentConfig.algo)
    if presets_dir is not None:
        preset = Path(presets_dir) / f"{algo}.yaml"
        if preset.exists():
            agent = deep_merge(load_raw(preset), agent)
    raw["agent"] = agent
    return ExperimentConfig.from_dict(raw)


def apply_overrides(raw: dict, overrides: list[str]) -> dict:
    for item in overrides:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"override {item!r} must look like key=value")
        set_dotted(raw, key.strip(), parse_value(value.strip()))
    return raw


def set_dotted(raw: dict, dotted_key: str, value: Any) -> None:
    *parents, leaf = dotted_key.split(".")
    node = raw
    for part in parents:
        node = node.setdefault(part, {})
    node[leaf] = value


def parse_value(text: str) -> Any:
    value = yaml.safe_load(text)
    if isinstance(value, str):  # YAML 1.1 reads "1e-3" as a string
        try:
            return float(value)
        except ValueError:
            return value
    return value


def deep_merge(base: dict, update: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _build(kind: type, raw: dict):
    defaults = kind()
    known = {f.name for f in fields(kind)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"unknown {kind.__name__} keys: {sorted(unknown)}")
    values = {key: _coerce(value, getattr(defaults, key), key) for key, value in raw.items()}
    return kind(**values)


def _coerce(value: Any, default: Any, key: str) -> Any:
    """Convert YAML scalars to the type of the field's default value."""
    if isinstance(default, bool):
        if not isinstance(value, bool):
            raise ValueError(f"{key} must be true or false, got {value!r}")
        return value
    if isinstance(default, float):
        return float(value)
    if isinstance(default, int):
        if isinstance(value, float) and not value.is_integer():
            raise ValueError(f"{key} must be an integer, got {value!r}")
        return int(value)
    if isinstance(default, list):
        return list(value)
    return value
