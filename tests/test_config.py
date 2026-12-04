from pathlib import Path

import pytest
import yaml

from merton.sweeps import expand_sweep, grid_keys, run_id
from merton.tasks import build_task
from merton.utils.config import ExperimentConfig, build_config, load_raw, parse_value

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
PRESETS = CONFIGS / "agents"


def test_defaults():
    cfg = ExperimentConfig.from_dict({})
    assert cfg.agent.algo == "ppo" and cfg.task.gamma == 2.0


@pytest.mark.parametrize(
    ("text", "expected"),
    [("1e-3", 1e-3), ("5", 5), ("[32, 32]", [32, 32]), ("false", False), ("ppo", "ppo")],
)
def test_parse_value(text, expected):
    assert parse_value(text) == expected


def test_overrides_are_typed():
    cfg = build_config({}, ["agent.lr=1e-3", "task.gamma=5", "agent.hidden=[32, 32]", "seed=4"])
    assert cfg.agent.lr == 1e-3 and isinstance(cfg.task.gamma, float)
    assert cfg.agent.hidden == [32, 32] and cfg.seed == 4


def test_unknown_keys_are_rejected():
    with pytest.raises(ValueError, match="unknown AgentConfig"):
        build_config({"agent": {"learning_rate": 0.1}})
    with pytest.raises(ValueError):
        build_config({}, ["train.iterations=2.5"])


def test_agent_preset_is_merged_under_experiment_values():
    cfg = build_config({"agent": {"algo": "a2c", "lr": 0.123}}, presets_dir=PRESETS)
    preset = yaml.safe_load((PRESETS / "a2c.yaml").read_text())
    assert cfg.agent.lr == 0.123
    assert cfg.agent.gae_lambda == preset["gae_lambda"]
    # the algorithm may also come from an override, which selects its preset
    assert build_config({}, ["agent.algo=pathwise"], PRESETS).agent.algo == "pathwise"


def test_base_inheritance(tmp_path):
    (tmp_path / "base.yaml").write_text(
        "name: base\ntask: {gamma: 3.0, n_steps: 6}\nsweep: {seeds: [0, 1]}\n"
    )
    (tmp_path / "child.yaml").write_text("base: base.yaml\nname: child\ntask: {gamma: 5.0}\n")
    raw = load_raw(tmp_path / "child.yaml")
    assert raw["name"] == "child"
    assert raw["task"] == {"gamma": 5.0, "n_steps": 6}
    assert "sweep" not in raw


def test_expand_sweep_and_run_ids():
    raw = {"sweep": {"seeds": [0, 1], "grid": {"agent.lr": [1e-3, 1e-2], "task.gamma": [2.0]}}}
    runs = expand_sweep(raw)
    assert len(runs) == 4
    assert runs[0] == ["agent.lr=0.001", "task.gamma=2.0", "seed=0"]
    assert run_id(runs[0]) == "lr=0.001__gamma=2.0__seed=0"
    assert expand_sweep({"seed": 7}) == [["seed=7"]]


def test_zipped_sweep_keys_vary_together():
    grid = {"task.horizon,task.n_steps": [[1.0, 4], [10.0, 40]], "agent.algo": ["ppo", "a2c"]}
    runs = expand_sweep({"sweep": {"seeds": [0], "grid": grid}})
    assert len(runs) == 4
    assert runs[0] == ["task.horizon=1.0", "task.n_steps=4", "agent.algo=ppo", "seed=0"]
    assert runs[-1] == ["task.horizon=10.0", "task.n_steps=40", "agent.algo=a2c", "seed=0"]
    assert run_id(runs[0]) == "horizon=1.0__n_steps=4__algo=ppo__seed=0"
    assert grid_keys(grid) == ["task.horizon", "task.n_steps", "agent.algo"]
    with pytest.raises(ValueError, match="must list 2 entries"):
        expand_sweep({"sweep": {"grid": {"task.horizon,task.n_steps": [[1.0]]}}})


@pytest.mark.parametrize(
    "path", sorted((CONFIGS / "experiments").glob("*.yaml")), ids=lambda path: path.stem
)
def test_every_sweep_point_of_the_experiments_builds(path):
    raw = load_raw(path)
    for overrides in expand_sweep(raw):
        build_task(build_config(raw, overrides, PRESETS).task)
