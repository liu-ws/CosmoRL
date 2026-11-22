"""Config-driven command-line interface for CosmoRL."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from .config import EnvironmentConfig, ExperimentConfig, load_config, write_default_config

if TYPE_CHECKING:
    from .rl.environment import FieldErrors


def build_parser() -> argparse.ArgumentParser:
    """Create the top-level CosmoRL CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="cosmorl",
        description="Config-driven Particle-Mesh cosmology simulation and PPO time-stepping.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_config_option(subparser: argparse.ArgumentParser, *, required: bool = False) -> None:
        subparser.add_argument(
            "-c",
            "--config",
            type=Path,
            required=required,
            help="Path to a TOML or JSON experiment configuration file (defaults to built-in values).",
        )

    add_config_option(subparsers.add_parser("simulate", help="Run a fixed-step Particle-Mesh simulation."))
    add_config_option(subparsers.add_parser("train", help="Train an O(3)-equivariant PPO time-step policy."))
    add_config_option(subparsers.add_parser("evaluate", help="Evaluate a policy checkpoint against fixed steps."))

    init_parser = subparsers.add_parser("init-config", help="Generate a default commented TOML configuration file.")
    init_parser.add_argument(
        "output",
        type=Path,
        nargs="?",
        default=Path("configs/experiment.toml"),
        help="Destination path for the generated TOML file (default: configs/experiment.toml).",
    )
    init_parser.add_argument(
        "-f",
        "--force",
        action="store_true",
        help="Overwrite the destination file if it already exists.",
    )

    add_config_option(
        subparsers.add_parser("validate-config", help="Validate a configuration file and print a summary."),
        required=True,
    )
    return parser


def _format_errors(errors: FieldErrors | None, env_config: EnvironmentConfig) -> str:
    if errors is None:
        return "failed"
    return (
        f"loss={errors.loss(env_config):.6g} "
        f"e_delta={errors.density:.6g} "
        f"e_power={errors.power:.6g} "
        f"cross_r={errors.correlation:.6g}"
    )


def _print_config_summary(config: ExperimentConfig, source: Path) -> None:
    sim = config.simulation
    env = config.environment
    pol = config.policy
    step_control = (
        f"budget={env.budget}"
        if env.step_cost is None
        else f"step_cost={env.step_cost:g}, max_steps={env.max_steps}"
    )
    print(f"Configuration valid: {source}")
    print(
        f"  runtime:    device={config.runtime.device}, threads={config.runtime.threads}\n"
        f"  simulation: grid={sim.grid_size}^3, particles={sim.resolved_particle_size}^3, "
        f"box={sim.box_mpc:g} Mpc, a=[{sim.a_initial:g}, {sim.a_final:g}], steps={sim.steps}\n"
        f"  mdp:        {step_control}, reference_steps={env.reference_steps}, "
        f"actions={list(env.actions)}, reward_every={env.reward_every or 'terminal'}\n"
        f"  policy:     channels={pol.channels}, kernel_size={pol.kernel_size}, "
        f"conv_layers={pol.conv_layers}, residual={pol.residual}, layer_normalization={pol.layer_normalization}, "
        f"head_hidden_dims={list(pol.head_hidden_dims)}"
    )


def _run_init_config(output: Path, force: bool) -> int:
    if output.exists() and not force:
        raise SystemExit(f"Refusing to overwrite existing file '{output}'. Pass --force to overwrite.")
    path = write_default_config(output)
    print(f"Wrote default configuration to {path}")
    return 0


def _run_validate_config(config_path: Path) -> int:
    config = load_config(config_path)
    _print_config_summary(config, config_path)
    return 0


def _run_simulate(config: ExperimentConfig) -> int:
    from .workflows import run_simulation

    result = run_simulation(config)
    print(
        f"device={result.device} a={result.a_final:g} particles={result.num_particles} "
        f"pm_steps={result.pm_steps} initial_delta_rms={result.initial_delta_rms:.6g} "
        f"final_delta_rms={result.final_delta_rms:.6g} mean_delta={result.mean_delta:.3g}"
    )
    if result.output_path is not None:
        print(f"snapshot={result.output_path}")
    return 0


def _run_train(config: ExperimentConfig) -> int:
    from .workflows import run_training

    result = run_training(
        config,
        on_update=lambda m: print(
            f"update={m.update} reward={m.mean_reward:.6g} "
            f"mean_pm_steps={m.mean_pm_steps:g} ppo_loss={m.ppo_loss:.6g} "
            f"mean_late_free_steps={m.mean_late_free_steps:.3g} failure_rate={m.failure_rate:.3g}",
            flush=True,
        ),
    )
    print(f"checkpoint={result.checkpoint_path}")
    return 0


def _run_evaluate(config: ExperimentConfig) -> int:
    from .workflows import run_evaluation

    result = run_evaluation(config)
    for item in result.episodes:
        print(
            f"seed={item.seed} policy pm_steps={item.policy_steps} "
            f"late_free_steps={item.late_free_steps} last_free_a={item.last_free_a} "
            f"{_format_errors(item.policy_errors, result.environment)}"
        )
        print(
            f"seed={item.seed} fixed  pm_steps={item.fixed_steps} "
            f"{_format_errors(item.fixed_errors, result.environment)}"
        )
        print(
            f"seed={item.seed} late_fine pm_steps={item.fixed_steps} "
            f"{_format_errors(item.late_fine_errors, result.environment)}"
        )
    print(f"failure_rate={result.failure_rate:.3g}")
    if config.evaluation.output_path is not None:
        print(f"comparison_csv={config.evaluation.output_path}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the `cosmorl` CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "init-config":
            return _run_init_config(args.output, args.force)
        if args.command == "validate-config":
            return _run_validate_config(args.config)

        config = load_config(args.config)
        handlers = {
            "simulate": _run_simulate,
            "train": _run_train,
            "evaluate": _run_evaluate,
        }
        return handlers[args.command](config)
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        raise SystemExit(f"Error: {error}") from error
