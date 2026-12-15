import json
import subprocess
import sys
from collections.abc import Generator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Literal, NamedTuple, cast
from unittest.mock import Mock

import numpy as np
import pytest
from numpy.typing import NDArray

pytestmark = pytest.mark.usefixtures("preserve_random_state")


@pytest.fixture
def training_rng() -> Generator[None, None, None]:
    """Restore Torch state around CPU training and evaluation without initializing CUDA."""
    torch = pytest.importorskip("torch")
    devices = (
        list(range(torch.cuda.device_count())) if torch.cuda.is_initialized() else []
    )
    with torch.random.fork_rng(devices=devices):
        yield


class _Box(NamedTuple):
    shape: tuple[int, ...]
    low: NDArray[np.float32]
    high: NDArray[np.float32]


@pytest.mark.usefixtures("training_rng")
def test_gae_bootstraps_timeouts_without_carrying_the_reset_episode_reward():
    torch = pytest.importorskip("torch")
    from examples.baselines.ppo.ppo import _advantages

    # At step zero the first world terminates, the second times out, and the
    # third continues. The first two observations are those seen before reset.
    rewards = torch.tensor([[1.0, 1.0, 1.0], [10.0, 10.0, 10.0]])
    values = torch.zeros_like(rewards)
    final_values = torch.tensor([[4.0, 4.0, 0.0], [0.0, 0.0, 0.0]])
    terminated = torch.tensor([[True, False, False], [True, True, True]])
    truncated = torch.tensor([[False, True, False], [False, False, False]])
    advantage = _advantages(
        rewards, values, final_values, terminated, truncated, gamma=0.5, gae_lambda=1.0
    )

    torch.testing.assert_close(
        advantage, torch.tensor([[1.0, 3.0, 6.0], [10.0, 10.0, 10.0]])
    )


@pytest.mark.usefixtures("training_rng")
def test_held_out_eval_counts_first_episodes_without_changing_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    from examples.baselines.ppo import ppo

    # A small policy exercises the actual PPO loop without spending time on matrix initialization.
    monkeypatch.setattr(ppo, "_mlp", ppo._linear)

    class Env:
        max_episode_steps = 2
        single_action_space = _Box(
            shape=(1,),
            low=np.array([-2], dtype=np.float32),
            high=np.array([3], dtype=np.float32),
        )

        single_observation_space = single_action_space

        def __init__(self, n: int):
            self.elapsed = np.zeros(n, dtype=np.int64)
            self.actions: list[NDArray[np.float32]] = []
            self.seeds: list[int] = []
            self.closed = False
            torch.rand(8)

        def reset(
            self,
            *,
            seed: int | None = None,
            options: dict[str, list[int]] | None = None,
        ) -> tuple[NDArray[np.float32], dict[str, object]]:
            if seed is not None:
                self.seeds.append(seed)
                # Mirror a backend that seeds Torch's process-wide generator on reset.
                torch.manual_seed(seed)
            ids = slice(None) if options is None else options["env_idx"]
            self.elapsed[ids] = 0
            return self.elapsed[:, None].astype(np.float32), {}

        def step(
            self, action: NDArray[np.float32]
        ) -> tuple[
            NDArray[np.float32],
            NDArray[np.float32],
            NDArray[np.bool_],
            NDArray[np.bool_],
            dict[str, object],
        ]:
            self.actions.append(action.copy())
            self.elapsed += 1
            if self.elapsed.size == 3:
                term = np.array([True, True, False]) & (self.elapsed == 1)
                # World 1 failed before this synthetic success and must stay failed.
                success = self.elapsed == [1, 2, 2]
                grasped = self.elapsed == [1, 2, -1]
            else:
                term = np.array([True, False]) & (self.elapsed == 1)
                success = term
                grasped = term
            return (
                self.elapsed[:, None].astype(np.float32),
                action[:, 0],
                term,
                self.elapsed >= self.max_episode_steps,
                {"success": success, "is_grasped": grasped},
            )

        def close(self):
            self.closed = True

    envs: list[Env] = []

    def create_env(args: ppo.Args, num_envs: int) -> Env:
        env = Env(num_envs)
        envs.append(env)
        return env

    args = ppo.Args(
        output_dir=tmp_path / "eval",
        device="cpu",
        num_envs=2,
        rollout_steps=2,
        updates=3,
        update_epochs=1,
        num_minibatches=1,
        eval_num_envs=3,
        eval_every=2,
        eval_seed=100,
        success_threshold=0.5,
        checkpoint_every=1,
    )
    ppo.train(args, env_factory=create_env)
    baseline = replace(
        args, output_dir=tmp_path / "baseline", eval_num_envs=0, checkpoint_every=0
    )
    ppo.train(baseline, env_factory=create_env)

    train_env, eval_env, baseline_env = envs
    assert all(env.closed for env in envs)
    np.testing.assert_array_equal(train_env.actions, baseline_env.actions)
    assert train_env.seeds == baseline_env.seeds == [args.seed]
    assert eval_env.seeds == [args.eval_seed] * 3

    eval_log = args.output_dir / "eval_metrics.jsonl"
    records = [json.loads(line) for line in eval_log.read_text().splitlines()]
    assert [record["update"] for record in records] == [0, 2, 3]
    assert [record["environment_steps"] for record in records] == [0, 8, 12]
    for i, record in enumerate(records):
        assert record["successes"] == 2
        assert record["episodes"] == 3
        assert record["success_rate"] == pytest.approx(2 / 3)
        assert record["grasped_episodes"] == 1
        first, second = eval_env.actions[2 * i : 2 * i + 2]
        assert record["mean_episode_return"] == pytest.approx(
            (first.sum(dtype=np.float64) + second[2, 0]) / 3
        )
        assert record["transitions_to_threshold"] == 0
        assert record["transitions_to_sustained_threshold"] == (None if i == 0 else 8)
    config = json.loads((args.output_dir / "config.json").read_text())
    assert config["action_low"] == [-2]
    assert config["action_high"] == [3]
    checkpoints = args.output_dir / "checkpoints"
    assert sorted(path.name for path in checkpoints.iterdir()) == [
        "update_000001.pt",
        "update_000002.pt",
    ]
    assert torch.load(checkpoints / "update_000002.pt")["environment_steps"] == 8
    assert torch.load(args.output_dir / "policy.pt")["environment_steps"] == 12
    assert not (baseline.output_dir / "eval_metrics.jsonl").exists()
    assert not (baseline.output_dir / "checkpoints").exists()


@pytest.mark.parametrize("hit", [False, True])
def test_time_to_confirm_distinguishes_training_and_wall_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hit: bool
) -> None:
    from examples.baselines.ppo import compare

    run = tmp_path / "newton"
    run.mkdir()
    (run / "config.json").write_text(json.dumps({"success_threshold": 0.8}))
    (run / "eval_metrics.jsonl").write_text(
        "\n".join(
            json.dumps({"update": i, "success_rate": rate})
            for i, rate in enumerate([1.0, float(hit), 1.0])
        )
    )
    (run / "metrics.jsonl").write_text(
        "\n".join(
            json.dumps(dict(update=i, elapsed_seconds=10 * i, training_seconds=6 * i))
            for i in (1, 2)
        )
    )
    monkeypatch.setattr(
        compare.subprocess, "run", Mock(return_value=SimpleNamespace(returncode=0))
    )
    _, summary = compare.run_backend("newton", [], tmp_path, [])
    assert summary["elapsed_to_sustained_seconds"] == (10 if hit else None)
    assert summary["training_to_sustained_seconds"] == (6 if hit else None)


@pytest.mark.usefixtures("training_rng")
def test_newton_ppo_horizon_applies_to_each_world(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from examples.baselines.ppo.ppo import Args, _environment_timing, _make_newton_env

    args = Args(
        output_dir=tmp_path / "ppo",
        device="cpu",
        sim_freq=240,
        control_freq=60,
        max_episode_steps=3,
        integrator="discrete",
    )
    env = _make_newton_env(args, 2)
    try:
        timing = _environment_timing(env, args)
        assert timing == {
            "effective_sim_freq": 240,
            "effective_control_freq": 60,
            "physics_steps_per_control": 4,
            "max_episode_steps": 3,
            "episode_seconds": 0.05,
        }
        obs, _ = env.reset(seed=17)
        action = np.column_stack([np.asarray(obs)[:, :7], np.ones(2)]).astype(
            np.float32
        )
        _, _, _, truncated, _ = env.step(action)
        np.testing.assert_array_equal(truncated, [False, False])
        env.reset(options={"env_idx": [1]})
        _, _, _, truncated, _ = env.step(action)
        np.testing.assert_array_equal(truncated, [False, False])
        _, _, _, truncated, _ = env.step(action)
        np.testing.assert_array_equal(truncated, [True, False])
    finally:
        env.close()


@pytest.mark.usefixtures("training_rng")
def test_ppo_rejects_episode_and_clock_readback_mismatch(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from examples.baselines.ppo.ppo import Args, TrainingEnv, _environment_timing

    args = Args(output_dir=tmp_path / "ppo", max_episode_steps=150)
    env = SimpleNamespace(sim_freq=240, control_freq=60, max_episode_steps=50)
    with pytest.raises(ValueError, match="episode limit"):
        _environment_timing(cast(TrainingEnv, env), args)
    env.max_episode_steps = 150
    env.control_freq = 20
    with pytest.raises(ValueError, match="environment clock"):
        _environment_timing(cast(TrainingEnv, env), args)


@pytest.mark.parametrize("count", ["0", "-1"])
def test_pair_requires_evaluation_before_launch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    count: str,
) -> None:
    from examples.baselines.ppo import compare

    output = tmp_path / "pair"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "compare",
            "--ms3-python",
            "unused",
            "--output-dir",
            str(output),
            "--eval-num-envs",
            count,
            "--device",
            "cuda",
        ],
    )
    with pytest.raises(SystemExit) as exc:
        compare.main()
    assert exc.value.code == 2
    assert "--eval-num-envs" in capsys.readouterr().err
    assert not output.exists()


def test_pair_revision_includes_staged_and_untracked_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib

    from examples.baselines.ppo import compare

    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=tmp_path, check=True)

    git("init", "-q")
    source = tmp_path / "mani_skill"
    source.mkdir()
    module = source / "task.py"
    module.write_bytes(b"steps = 50\n")
    git("add", ".")
    git(
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.org",
        "commit",
        "-qm",
        "base",
    )
    monkeypatch.setattr(compare, "ROOT", tmp_path)
    clean = compare.record_revision(tmp_path)
    assert not clean["git_dirty"]
    assert not (tmp_path / "source.patch").exists()
    module.write_bytes(b"steps = 150\n")
    git("add", "mani_skill/task.py")
    extra = source / "extra.py"
    extra.write_bytes(b"mode = 'discrete'\n")
    changed = compare.record_revision(tmp_path)
    assert changed["git_revision"] == clean["git_revision"]
    assert changed["git_dirty"]
    patch = (tmp_path / "source.patch").read_bytes()
    assert b"+steps = 150" in patch
    assert changed["source_patch_sha256"] == hashlib.sha256(patch).hexdigest()
    assert changed["untracked_python_sha256"] == {
        "mani_skill/extra.py": hashlib.sha256(extra.read_bytes()).hexdigest()
    }


@pytest.mark.parametrize(
    ("flag", "value"),
    [
        ("--learning-rate", "nan"),
        ("--learning-rate", "inf"),
        ("--gamma", "1.1"),
        ("--gae-lambda", "-1"),
        ("--rollout-steps", "0"),
        ("--num-minibatches", "3"),
        ("--update-epochs", "0"),
        ("--eval-every", "0"),
        ("--seed", "10000"),
    ],
)
def test_invalid_pair_schedule_does_not_create_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flag: str, value: str
) -> None:
    from examples.baselines.ppo import compare

    output = tmp_path / "pair"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "compare",
            "--ms3-python",
            "unused",
            "--output-dir",
            str(output),
            "--device",
            "cpu",
            flag,
            value,
        ],
    )
    with pytest.raises(SystemExit) as exc:
        compare.main()
    assert exc.value.code == 2
    assert not output.exists()


@pytest.mark.parametrize(
    ("mode", "expected"), [("timeout_only", -1.5), ("ms3_final_value", 0.5)]
)
@pytest.mark.usefixtures("training_rng")
def test_terminal_objective_and_timeout_overlap(
    mode: Literal["timeout_only", "ms3_final_value"], expected: float
) -> None:
    torch = pytest.importorskip("torch")
    from examples.baselines.ppo.ppo import _advantages

    # At gamma=.8 and V=2.5 a reward of 1 at success yields negative
    # advantage under the episodic objective. Success takes priority over
    # timeout even at the horizon. Neither trace reaches the next episode.
    values = torch.full((2, 3), 2.5)
    reward = torch.tensor([[1.0, 1.0, 1.0], [30.0, 30.0, 30.0]])
    term = torch.tensor([[True, True, False], [False, False, False]])
    trunc = torch.tensor([[False, True, True], [False, False, False]])
    a = _advantages(reward, values, values, term, trunc, 0.8, 0.9, mode)
    torch.testing.assert_close(a[0], torch.tensor([expected, expected, 0.5]))


@pytest.mark.usefixtures("training_rng")
def test_ppo_summary_reports_training_and_evaluation_limits(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from examples.baselines.ppo.ppo import Args, train

    args = Args(
        output_dir=tmp_path / "summary",
        device="cpu",
        iteration_warnings="summary",
        num_envs=2,
        rollout_steps=2,
        update_epochs=1,
        num_minibatches=1,
        updates=1,
        max_episode_steps=2,
        eval_num_envs=1,
        control_mode="pd_joint_delta_pos",
    )
    train(args)
    final = json.loads((args.output_dir / "final_runtime.json").read_text())
    for name in ("runtime", "eval_runtime"):
        sim = final[name]["simulation"]
        assert sim["config"]["iteration_warnings"] == "summary"
        assert sim["compiled"]["capacity_check"]
        assert not any(sim["compiled"]["iteration_warning_prints"].values())
        assert sim["iteration_flags_since_compile"]["world_steps"] == 16


@pytest.mark.usefixtures("training_rng")
def test_steel_ppo_records_actual_solver_and_rejects_mujoco_options(
    tmp_path: Path,
) -> None:
    pytest.importorskip("torch")
    from examples.baselines.ppo.ppo import Args, train

    args = Args(
        output_dir=tmp_path / "steel",
        device="cpu",
        solver="steel",
        steel_rows=320,
        steel_deterministic_solve=True,
        target_kl=1e-8,
        num_envs=2,
        rollout_steps=2,
        update_epochs=4,
        num_minibatches=1,
        updates=1,
        max_episode_steps=2,
        control_mode="pd_joint_delta_pos",
    )
    with pytest.raises(ValueError, match="integrator"):
        train(replace(args, integrator="discrete"))
    with pytest.raises(ValueError, match="iteration-warnings"):
        train(replace(args, iteration_warnings="summary"))
    with pytest.raises(ValueError, match="solver steel"):
        train(replace(args, solver="mj_warp"))
    for value in (0, -0.1, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="target_kl"):
            train(replace(args, target_kl=value))
    assert not args.output_dir.exists()
    train(args)
    config = json.loads((args.output_dir / "config.json").read_text())
    assert config["effective_solver"] == "steel"
    assert config["effective_integrator"] == "symplectic_euler"
    compiled = config["runtime"]["simulation"]["compiled"]
    assert compiled["solver_implementation"] == "SolverSteel"
    assert compiled["capacity_check"]
    assert compiled["solver_determinism"] == "RUN_TO_RUN"
    final = json.loads((args.output_dir / "final_runtime.json").read_text())
    settings = final["runtime"]["simulation"]["compiled"]
    assert settings["articulation_constraint_max"] == 320
    assert settings["constraint_row_watermarks"]["articulation_raw_high_water"] > 0
    record = json.loads((args.output_dir / "metrics.jsonl").read_text())
    assert record["stopped_by_kl"] and record["max_minibatch_kl"] > args.target_kl
    assert 0 < record["optimizer_steps"] == record["optimizer_steps_this_update"] < 4
    assert 0 <= record["clip_fraction"] <= 1
    assert (args.output_dir / "policy.pt").is_file()


@pytest.mark.usefixtures("training_rng")
def test_absorbing_success_value_does_not_leak_across_resets():
    torch = pytest.importorskip("torch")
    from examples.baselines.ppo.ppo import _advantages

    # Success, simultaneous success and timeout, failed terminal, pure
    # timeout. Extreme rewards from the next episode must never propagate.
    r = torch.tensor([[1.0, 1.0, 0.0, 0.5], [99.0, 99.0, 99.0, 99.0]])
    v = torch.full_like(r, 2.5)
    end = torch.tensor([[True, True, True, False], [False] * 4])
    limit = torch.tensor([[False, True, False, True], [False] * 4])
    success = torch.tensor([[True, True, False, False], [False] * 4])
    before = r.clone()
    a = _advantages(r, v, v, end, limit, 0.8, 0.9, "absorbing_success", success)
    torch.testing.assert_close(a[0], torch.tensor([2.5, 2.5, -2.5, 0.0]))
    torch.testing.assert_close(before, r)
    with pytest.raises(ValueError, match="gamma"):
        _advantages(r, v, v, end, limit, 1.0, 0.9, "absorbing_success", success)
    with pytest.raises(ValueError, match="mask"):
        _advantages(r, v, v, end, limit, 0.8, 0.9, "absorbing_success")


@pytest.mark.usefixtures("training_rng")
def test_ppo_absorbing_success_is_opt_in_and_preserves_rewards(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from examples.baselines.ppo.ppo import Args, train

    args = Args(
        output_dir=tmp_path / "absorb",
        device="cpu",
        num_envs=2,
        rollout_steps=2,
        updates=1,
        update_epochs=1,
        num_minibatches=1,
        max_episode_steps=1,
        bootstrap_mode="absorbing_success",
    )
    with pytest.raises(ValueError, match="gamma"):
        train(replace(args, gamma=1.0))
    assert not args.output_dir.exists()
    train(args)
    cfg = json.loads((args.output_dir / "config.json").read_text())
    assert cfg["absorbing_success_target"] == pytest.approx(5)
    assert cfg["reward_mode"] == "normalized_dense"
    record = json.loads((args.output_dir / "metrics.jsonl").read_text())
    assert record["absorbing_successes"] == record["terminated"]
    assert record["termination_bootstraps"] == 0
    assert 0 <= record["reward_mean"] <= 1


@pytest.mark.usefixtures("training_rng")
def test_ppo_uses_absorbing_target_on_an_actual_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("torch")
    from examples.baselines.ppo import ppo

    # The zero input and zero initial biases give V(s)=0 before the first
    # optimizer step. The reported terminal advantage is therefore the target.
    monkeypatch.setattr(ppo, "_mlp", ppo._linear)

    class OneStep:
        max_episode_steps = 1
        single_action_space = _Box(
            shape=(1,), low=np.array([-1], np.float32), high=np.array([1], np.float32)
        )
        single_observation_space = single_action_space

        def reset(
            self,
            *,
            seed: int | None = None,
            options: dict[str, list[int]] | None = None,
        ) -> tuple[NDArray[np.float32], dict[str, object]]:
            return np.zeros((2, 1), np.float32), {}

        def step(
            self, action: NDArray[np.float32]
        ) -> tuple[
            NDArray[np.float32],
            NDArray[np.float32],
            NDArray[np.bool_],
            NDArray[np.bool_],
            dict[str, object],
        ]:
            # World zero succeeds on its last action. World one only times out.
            success = np.array([True, False])
            return (
                np.ones_like(action),
                success.astype(np.float32),
                success,
                np.ones(2, np.bool_),
                {"success": success},
            )

        def close(self) -> None:
            pass

    args = ppo.Args(
        output_dir=tmp_path / "success",
        device="cpu",
        num_envs=2,
        rollout_steps=2,
        updates=1,
        update_epochs=1,
        num_minibatches=1,
    )
    assert args.bootstrap_mode == "timeout_only" and args.target_kl is None
    # The adapter must know its role even when the two batch sizes coincide.
    roles: list[str] = []

    def factory(role: str) -> OneStep:
        roles.append(role)
        return OneStep()

    ppo.train(
        replace(args, bootstrap_mode="absorbing_success", eval_num_envs=2),
        env_factory=lambda args, n: factory("train"),
        eval_env_factory=lambda args, n: factory("eval"),
    )
    assert roles == ["train", "eval"]
    record = json.loads((args.output_dir / "metrics.jsonl").read_text())
    assert record["absorbing_successes"] == record["terminated"] == 2
    assert record["mean_termination_advantage"] == pytest.approx(1 / (1 - args.gamma))
    assert record["time_limit_bootstraps"] == 2
    assert record["reward_mean"] == 0.5
