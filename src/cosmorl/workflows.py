"""High-level programmatic workflows for simulation, PPO training, and evaluation."""

from __future__ import annotations

import csv
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from math import ceil, exp, log
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import torch

from .config import (
    CosmologyConfig,
    EnvironmentConfig,
    ExperimentConfig,
    PolicyConfig,
    RuntimeConfig,
    SimulationConfig,
)
from .physics.cosmology import InitialConditions
from .physics.pm import Integrator, ParticleState, PeriodicMesh, fixed_targets
from .rl.environment import FieldErrors, ObservationScales, TimeStepEnvironment
from .rl.network import ActorCritic
from .rl.ppo import collect_episode, evaluate_episode, update_policy


@dataclass(frozen=True)
class SimulationResult:
    """Summary of a fixed-step Particle-Mesh simulation run."""

    device: str
    a_final: float
    num_particles: int
    pm_steps: int
    initial_delta_rms: float
    final_delta_rms: float
    mean_delta: float
    output_path: Path | None
    state: ParticleState


@dataclass(frozen=True)
class UpdateMetrics:
    """Per-update PPO training metrics."""

    update: int
    mean_reward: float
    mean_pm_steps: float
    ppo_loss: float
    mean_late_free_steps: float = 0.0
    failure_rate: float = 0.0


@dataclass(frozen=True)
class TrainingResult:
    """Summary of a completed PPO training run."""

    checkpoint_path: Path
    next_seed: int
    history: tuple[UpdateMetrics, ...]


@dataclass(frozen=True)
class EvaluationEpisodeResult:
    """Same-cost comparison between a policy and deterministic schedules."""

    seed: int
    policy_steps: int
    fixed_steps: int
    policy_errors: FieldErrors | None
    fixed_errors: FieldErrors
    late_fine_errors: FieldErrors | None = None
    late_free_steps: int = 0
    last_free_a: float | None = None


@dataclass(frozen=True)
class EvaluationResult:
    """Aggregated evaluation results across seeds."""

    checkpoint_path: Path
    environment: EnvironmentConfig
    episodes: tuple[EvaluationEpisodeResult, ...]

    @property
    def failure_rate(self) -> float:
        return sum(item.policy_errors is None for item in self.episodes) / len(self.episodes)


def resolve_device(runtime: RuntimeConfig) -> torch.device:
    """Configure PyTorch CPU threads and resolve the execution device."""
    torch.set_num_threads(runtime.threads)
    backend = ("cuda" if torch.cuda.is_available() else "cpu") if runtime.device == "auto" else runtime.device
    if backend == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested in runtime.device, but no CUDA device is available.")
    return torch.device(backend)


def build_simulation(
    simulation: SimulationConfig,
    cosmology: CosmologyConfig,
    device: torch.device,
) -> tuple[Integrator, InitialConditions]:
    """Construct the CLASS initial condition generator and periodic PM integrator."""
    initial = InitialConditions(
        size=simulation.resolved_particle_size,
        box_mpc=simulation.box_mpc,
        a_initial=simulation.a_initial,
        cosmology=cosmology,
        device=device,
    )
    mesh = PeriodicMesh(simulation.grid_size, initial.background.omega_m, device)
    return Integrator(mesh, initial.background), initial


def save_checkpoint(data: dict[str, Any], path: str | Path) -> Path:
    """Atomically save a PyTorch checkpoint to disk."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(data, temporary)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def load_checkpoint(path: str | Path) -> dict[str, Any]:
    """Load a saved PyTorch checkpoint safely on CPU."""
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")
    return torch.load(checkpoint_path, map_location="cpu", weights_only=True)


def late_fine_targets(config: EnvironmentConfig, steps: int) -> Iterator[float]:
    """Schedule coarse early steps followed by finer late steps with exact step count."""
    start, end = config.a_initial, config.a_final
    interval = log(end / start)
    average = interval / steps
    fine = max((action for action in config.actions if action <= average), default=average)
    coarse = min((action for action in config.actions if action >= average), default=average)
    if not fine < average < coarse:
        yield from fixed_targets(start, end, steps)
        return

    coarse_steps = min(steps - 1, ceil(interval / coarse) - 1, ceil((interval - steps * fine) / (coarse - fine)))
    for index in range(1, coarse_steps + 1):
        yield start * exp(index * coarse)
    start *= exp(coarse_steps * coarse)
    remaining = steps - coarse_steps
    if (remaining - 1) * fine < log(end / start) <= remaining * fine:
        for index in range(1, remaining):
            yield start * exp(index * fine)
        yield end
    else:
        yield from fixed_targets(start, end, remaining)


def run_simulation(config: ExperimentConfig) -> SimulationResult:
    """Run a fixed-step PM simulation defined by config.simulation."""
    device = resolve_device(config.runtime)
    sim = config.simulation
    integrator, initial = build_simulation(sim, config.cosmology, device)
    state = integrator.initialize(sim.a_initial, *initial.sample(sim.seed))
    initial_rms = state.delta.square().mean().sqrt().item()
    state = integrator.advance_fixed(state, sim.a_final, sim.steps)
    final_rms = state.delta.square().mean().sqrt().item()
    mean_delta = state.delta.mean().item()

    saved_path: Path | None = None
    if sim.output_path is not None:
        saved_path = save_checkpoint(
            {
                **sim.to_mesh_dict(),
                "cosmology": asdict(config.cosmology),
                "a": state.a,
                "seed": sim.seed,
                "positions": state.positions.cpu(),
                "momentum": state.momentum.cpu(),
                "density_contrast": state.delta.cpu(),
            },
            sim.output_path,
        )

    return SimulationResult(
        device=str(device),
        a_final=state.a,
        num_particles=len(state.positions),
        pm_steps=sim.steps,
        initial_delta_rms=initial_rms,
        final_delta_rms=final_rms,
        mean_delta=mean_delta,
        output_path=saved_path,
        state=state,
    )


def run_training(
    config: ExperimentConfig,
    *,
    on_update: Callable[[UpdateMetrics], None] | None = None,
) -> TrainingResult:
    """Train an O(3)-equivariant PPO time-step policy and save a checkpoint."""
    device = resolve_device(config.runtime)
    integrator, initial = build_simulation(config.simulation, config.cosmology, device)
    environment = TimeStepEnvironment(integrator, initial, config.environment)
    seeds_per_update = config.training.episodes_per_update // config.training.attempts_per_seed
    if config.environment.normalize_inputs:
        calibration_count = min(3, config.training.updates * seeds_per_update)
        environment.calibrate_observations(range(config.training.seed, config.training.seed + calibration_count))

    torch.manual_seed(config.training.seed)
    policy = ActorCritic.from_config(len(config.environment.actions), config.policy).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=config.ppo.learning_rate)

    next_seed = config.training.seed
    history: list[UpdateMetrics] = []
    for update in range(1, config.training.updates + 1):
        rollouts = [
            collect_episode(
                environment,
                policy,
                seed,
                gae_lambda=config.ppo.gae_lambda,
                offload_observations=config.training.offload_observations,
            )
            for seed in range(next_seed, next_seed + seeds_per_update)
            for _ in range(config.training.attempts_per_seed)
        ]
        next_seed += seeds_per_update
        loss = update_policy(policy, optimizer, rollouts, config.ppo)
        metrics = UpdateMetrics(
            update=update,
            mean_reward=sum(r.reward for r in rollouts) / len(rollouts),
            mean_pm_steps=sum(len(r.observations) for r in rollouts) / len(rollouts),
            ppo_loss=loss,
            mean_late_free_steps=sum(r.late_free_steps for r in rollouts) / len(rollouts),
            failure_rate=sum(not r.successful for r in rollouts) / len(rollouts),
        )
        history.append(metrics)
        del rollouts
        if on_update is not None:
            on_update(metrics)

    checkpoint_path = save_checkpoint(
        {
            "policy": policy.state_dict(),
            "policy_config": asdict(config.policy),
            "cosmology": asdict(config.cosmology),
            "simulation": config.simulation.to_mesh_dict(),
            "environment": asdict(config.environment),
            "observation_scales": (
                asdict(environment.observation_scales) if environment.observation_scales is not None else None
            ),
            "ppo": asdict(config.ppo),
            "next_seed": next_seed,
        },
        config.training.output_path,
    )
    return TrainingResult(
        checkpoint_path=checkpoint_path,
        next_seed=next_seed,
        history=tuple(history),
    )


def _restore_from_checkpoint(
    checkpoint: dict[str, Any],
    device: torch.device,
) -> tuple[ActorCritic, TimeStepEnvironment, Integrator, EnvironmentConfig]:
    """Reconstruct policy, environment, and integrator from a training checkpoint."""
    env_cfg = EnvironmentConfig(**checkpoint["environment"])
    scales_data = checkpoint.get("observation_scales")
    if env_cfg.normalize_inputs and scales_data is None:
        raise ValueError("Checkpoint is missing calibrated observation scales.")
    observation_scales = ObservationScales(**scales_data) if scales_data is not None else None

    policy_cfg = PolicyConfig(**checkpoint["policy_config"])
    cosmology_cfg = CosmologyConfig(**checkpoint["cosmology"])
    sim_raw = checkpoint["simulation"]
    sim_cfg = SimulationConfig(
        grid_size=sim_raw["grid_size"],
        particle_size=sim_raw["particle_size"],
        box_mpc=sim_raw["box_mpc"],
        a_initial=sim_raw["a_initial"],
        a_final=env_cfg.a_final,
    )

    policy = ActorCritic.from_config(len(env_cfg.actions), policy_cfg)
    policy.load_state_dict(checkpoint["policy"])
    policy.to(device)
    policy.eval()

    integrator, initial = build_simulation(sim_cfg, cosmology_cfg, device)
    environment = TimeStepEnvironment(
        integrator,
        initial,
        env_cfg,
        observation_scales=observation_scales,
    )
    return policy, environment, integrator, env_cfg


def _write_evaluation_csv(result: EvaluationResult, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    output = NamedTemporaryFile(dir=target.parent, mode="w", newline="", encoding="utf-8", delete=False)
    temporary = Path(output.name)
    try:
        with output:
            writer = csv.writer(output)
            writer.writerow(
                (
                    "seed",
                    "method",
                    "pm_steps",
                    "density_rms_pct",
                    "power_rms_pct",
                    "cross_correlation",
                    "failed",
                    "late_free_steps",
                    "last_free_a",
                )
            )
            for item in result.episodes:
                for method, errors in (
                    ("policy", item.policy_errors),
                    ("fixed", item.fixed_errors),
                    ("late_fine", item.late_fine_errors),
                ):
                    metric = (
                        ("", "", "")
                        if errors is None
                        else (errors.density_rms_pct, errors.power_rms_pct, errors.correlation)
                    )
                    trace = (item.late_free_steps, item.last_free_a) if method == "policy" else ("", "")
                    writer.writerow((item.seed, method, item.policy_steps, *metric, errors is None, *trace))
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def run_evaluation(config: ExperimentConfig) -> EvaluationResult:
    """Evaluate a policy greedily against deterministic schedules at its actual cost."""
    eval_cfg = config.evaluation
    csv_path = Path(eval_cfg.output_path) if eval_cfg.output_path is not None else None
    if csv_path is not None and csv_path.resolve() == Path(eval_cfg.checkpoint_path).resolve():
        raise ValueError("The evaluation CSV path must differ from the checkpoint path.")

    device = resolve_device(config.runtime)
    checkpoint = load_checkpoint(eval_cfg.checkpoint_path)
    policy, environment, integrator, env_cfg = _restore_from_checkpoint(checkpoint, device)

    first_seed = checkpoint["next_seed"] if eval_cfg.seed is None else eval_cfg.seed
    results: list[EvaluationEpisodeResult] = []
    for seed in range(first_seed, first_seed + eval_cfg.episodes):
        outcome = evaluate_episode(environment, policy, seed)
        steps = environment.steps_used
        baseline = integrator.advance_fixed(environment.initial_state, env_cfg.a_final, steps)
        fixed_errors = environment.errors(baseline)
        del baseline

        late_fine = environment.initial_state
        for target in late_fine_targets(env_cfg, steps):
            late_fine = integrator.step(late_fine, target)

        results.append(
            EvaluationEpisodeResult(
                seed=seed,
                policy_steps=steps,
                fixed_steps=steps,
                policy_errors=outcome.errors,
                fixed_errors=fixed_errors,
                late_fine_errors=environment.errors(late_fine),
                late_free_steps=environment.late_free_steps,
                last_free_a=environment.last_free_a,
            )
        )

    result = EvaluationResult(
        checkpoint_path=Path(eval_cfg.checkpoint_path),
        environment=env_cfg,
        episodes=tuple(results),
    )
    if csv_path is not None:
        _write_evaluation_csv(result, csv_path)
    return result
