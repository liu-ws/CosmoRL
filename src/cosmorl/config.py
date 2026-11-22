"""Structured configuration schemas and TOML/JSON loader for CosmoRL."""

from __future__ import annotations

import json
import tomllib
from dataclasses import asdict, dataclass, field, fields
from math import ceil, exp, isfinite, log
from pathlib import Path
from typing import Any, Literal, TypeVar

DeviceType = Literal["auto", "cpu", "cuda"]
_ConfigT = TypeVar("_ConfigT")


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and isfinite(value)


def _require_int(value: Any, name: str, *, minimum: int | None = None) -> None:
    if not _is_int(value) or (minimum is not None and value < minimum):
        bound = f" >= {minimum}" if minimum is not None else ""
        raise ValueError(f"{name} must be an integer{bound}, got {value!r}.")


def _require_float(value: Any, name: str, *, positive: bool = False, non_negative: bool = False) -> None:
    if not _is_finite_number(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}.")
    if positive and value <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}.")
    if non_negative and value < 0:
        raise ValueError(f"{name} must be non-negative, got {value!r}.")


def _require_bool(value: Any, name: str) -> None:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool, got {value!r}.")


def _require_path_str(value: Any, name: str, *, allow_none: bool = False) -> None:
    if value is None and allow_none:
        return
    if not isinstance(value, str) or not value.strip():
        suffix = " or omitted" if allow_none else ""
        raise ValueError(f"{name} must be a non-empty path string{suffix}, got {value!r}.")


def _require_scale_bounds(a_initial: Any, a_final: Any, section: str) -> None:
    if not (
        _is_finite_number(a_initial)
        and _is_finite_number(a_final)
        and 0.0 < a_initial < a_final <= 1.0
    ):
        raise ValueError(f"{section} requires 0 < a_initial < a_final <= 1.")


def _check_unknown_keys(section: str, data: dict[str, Any], allowed: set[str]) -> None:
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ValueError(f"Unknown key(s) in [{section}]: {', '.join(unknown)}.")


def _extract_section(raw: dict[str, Any], name: str, schema: type[_ConfigT]) -> dict[str, Any]:
    value = raw.get(name, {})
    if not isinstance(value, dict):
        raise ValueError(f"Section [{name}] must be a table/mapping.")
    allowed = {item.name for item in fields(schema)}  # type: ignore[arg-type]
    _check_unknown_keys(name, value, allowed)
    return dict(value)


def _fmt_bool(flag: bool) -> str:
    return "true" if flag else "false"


@dataclass(frozen=True)
class RuntimeConfig:
    """Execution device and CPU threading settings."""

    device: DeviceType = "auto"
    threads: int = 4

    def __post_init__(self) -> None:
        if self.device not in ("auto", "cpu", "cuda"):
            raise ValueError(f"runtime.device must be 'auto', 'cpu', or 'cuda', got {self.device!r}.")
        _require_int(self.threads, "runtime.threads", minimum=1)


@dataclass(frozen=True)
class CosmologyConfig:
    """Flat LambdaCDM cosmological parameters passed to CLASS."""

    h: float = 0.674
    omega_b: float = 0.0224
    omega_cdm: float = 0.120
    scalar_amplitude: float = 2.1e-9
    scalar_index: float = 0.965

    def __post_init__(self) -> None:
        _require_float(self.h, "cosmology.h", positive=True)
        _require_float(self.omega_b, "cosmology.omega_b", positive=True)
        _require_float(self.omega_cdm, "cosmology.omega_cdm", positive=True)
        _require_float(self.scalar_amplitude, "cosmology.scalar_amplitude", positive=True)
        _require_float(self.scalar_index, "cosmology.scalar_index")


@dataclass(frozen=True)
class SimulationConfig:
    """Particle-Mesh box geometry and fixed-step integration parameters."""

    grid_size: int = 16
    particle_size: int | None = None
    box_mpc: float = 100.0
    a_initial: float = 0.05
    a_final: float = 1.0
    steps: int = 64
    seed: int = 0
    output_path: str | None = None

    def __post_init__(self) -> None:
        _require_int(self.grid_size, "simulation.grid_size", minimum=2)
        resolved_particles = self.grid_size if self.particle_size is None else self.particle_size
        _require_int(resolved_particles, "simulation.particle_size", minimum=3)
        object.__setattr__(self, "particle_size", resolved_particles)
        _require_float(self.box_mpc, "simulation.box_mpc", positive=True)
        _require_scale_bounds(self.a_initial, self.a_final, "simulation")
        _require_int(self.steps, "simulation.steps", minimum=1)
        _require_int(self.seed, "simulation.seed")
        _require_path_str(self.output_path, "simulation.output_path", allow_none=True)

    @property
    def resolved_particle_size(self) -> int:
        return self.particle_size  # type: ignore[return-value]

    def to_mesh_dict(self) -> dict[str, Any]:
        """Serialize box/grid geometry stored inside simulation and policy checkpoints."""
        return {
            "grid_size": self.grid_size,
            "particle_size": self.resolved_particle_size,
            "box_mpc": float(self.box_mpc),
            "a_initial": float(self.a_initial),
        }


@dataclass(frozen=True)
class EnvironmentConfig:
    """Adaptive time-stepping settings with a hard budget or per-step cost."""

    a_initial: float = 0.05
    a_final: float = 1.0
    budget: int = 48
    reference_steps: int | None = None
    actions: tuple[float, ...] = (0.01, 0.02, 0.04, 0.08)
    density_scale: float = 1e-6
    power_scale: float = 1e-6
    reward_every: int | None = None
    normalize_inputs: bool = False
    step_cost: float | None = None
    max_steps: int = 120
    progress_reward: float = 0.0

    def __post_init__(self) -> None:
        _require_scale_bounds(self.a_initial, self.a_final, "environment")
        actions_tuple = tuple(float(step) for step in self.actions)
        if not actions_tuple or any(not _is_finite_number(step) or step <= 0 for step in actions_tuple):
            raise ValueError("environment.actions must be a non-empty sequence of positive numbers.")
        object.__setattr__(self, "actions", actions_tuple)

        _require_int(self.budget, "environment.budget", minimum=1)
        _require_int(self.max_steps, "environment.max_steps", minimum=1)
        if self.step_cost is not None:
            _require_float(self.step_cost, "environment.step_cost", non_negative=True)
        _require_float(self.progress_reward, "environment.progress_reward", non_negative=True)
        if self.minimum_steps(self.a_initial) > self.step_limit:
            raise ValueError("The PM step limit cannot reach a_final even using the largest time step.")

        resolved_ref = 4 * self.step_limit if self.reference_steps is None else self.reference_steps
        _require_int(resolved_ref, "environment.reference_steps", minimum=1)
        if resolved_ref <= self.step_limit:
            raise ValueError("environment.reference_steps must be strictly greater than the PM step limit.")
        object.__setattr__(self, "reference_steps", resolved_ref)

        _require_float(self.density_scale, "environment.density_scale", positive=True)
        _require_float(self.power_scale, "environment.power_scale", positive=True)
        if self.reward_every is not None:
            _require_int(self.reward_every, "environment.reward_every", minimum=1)
        _require_bool(self.normalize_inputs, "environment.normalize_inputs")

    @property
    def step_limit(self) -> int:
        return self.budget if self.step_cost is None else self.max_steps

    def minimum_steps(self, a: float) -> int:
        """Minimum number of remaining KDK steps required to reach a_final."""
        return ceil(log(self.a_final / a) / max(self.actions) - 1e-10)

    def legal_targets(self, a: float, remaining: int) -> tuple[float | None, ...]:
        """Return legal target scale factors under the hard budget or soft step cost."""
        interval = log(self.a_final / a)
        legal: list[float | None] = []
        seen: set[float] = set()
        for step_size in self.actions:
            target = self.a_final if step_size >= interval - 1e-12 else a * exp(step_size)
            too_expensive = self.step_cost is None and self.minimum_steps(target) >= remaining
            if target in seen or target <= a or too_expensive:
                legal.append(None)
            else:
                legal.append(target)
                seen.add(target)
        return tuple(legal)


@dataclass(frozen=True)
class PolicyConfig:
    """Architecture hyperparameters for the O(3)-equivariant Actor-Critic."""

    channels: int = 8
    kernel_size: int = 3
    conv_layers: int = 2
    residual: bool = False
    hidden_dim: int = 32
    layer_normalization: bool = False
    head_hidden_dims: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        _require_int(self.channels, "policy.channels", minimum=1)
        _require_int(self.kernel_size, "policy.kernel_size", minimum=1)
        if self.kernel_size % 2 == 0:
            raise ValueError(f"policy.kernel_size must be an odd integer, got {self.kernel_size!r}.")
        _require_int(self.conv_layers, "policy.conv_layers", minimum=1)
        _require_bool(self.residual, "policy.residual")
        _require_bool(self.layer_normalization, "policy.layer_normalization")
        _require_int(self.hidden_dim, "policy.hidden_dim", minimum=1)
        if not isinstance(self.head_hidden_dims, (list, tuple)):
            raise ValueError("policy.head_hidden_dims must be an array of positive integers.")
        for width in self.head_hidden_dims:
            _require_int(width, "policy.head_hidden_dims entry", minimum=1)
        object.__setattr__(self, "head_hidden_dims", tuple(self.head_hidden_dims))


@dataclass(frozen=True)
class PPOConfig:
    """PPO optimization and GAE hyperparameters."""

    learning_rate: float = 3e-4
    epochs: int = 4
    minibatch_size: int = 8
    clip_ratio: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    gae_lambda: float = 0.95
    max_grad_norm: float = 0.5
    decision_steps_only: bool = True

    def __post_init__(self) -> None:
        _require_float(self.learning_rate, "ppo.learning_rate", positive=True)
        _require_int(self.epochs, "ppo.epochs", minimum=1)
        _require_int(self.minibatch_size, "ppo.minibatch_size", minimum=1)
        _require_float(self.clip_ratio, "ppo.clip_ratio", positive=True)
        _require_float(self.value_coef, "ppo.value_coef", non_negative=True)
        _require_float(self.entropy_coef, "ppo.entropy_coef", non_negative=True)
        if not (_is_finite_number(self.gae_lambda) and 0.0 <= self.gae_lambda <= 1.0):
            raise ValueError(f"ppo.gae_lambda must be in [0, 1], got {self.gae_lambda!r}.")
        _require_float(self.max_grad_norm, "ppo.max_grad_norm", positive=True)
        _require_bool(self.decision_steps_only, "ppo.decision_steps_only")


@dataclass(frozen=True)
class TrainingConfig:
    """Training loop schedule and checkpoint destination."""

    seed: int = 0
    updates: int = 2
    episodes_per_update: int = 2
    output_path: str = "outputs/policy.pt"
    attempts_per_seed: int = 1
    offload_observations: bool = False

    def __post_init__(self) -> None:
        _require_int(self.seed, "training.seed")
        _require_int(self.updates, "training.updates", minimum=1)
        _require_int(self.episodes_per_update, "training.episodes_per_update", minimum=1)
        _require_int(self.attempts_per_seed, "training.attempts_per_seed", minimum=1)
        if self.episodes_per_update % self.attempts_per_seed:
            raise ValueError("training.episodes_per_update must be divisible by training.attempts_per_seed.")
        _require_bool(self.offload_observations, "training.offload_observations")
        _require_path_str(self.output_path, "training.output_path")


@dataclass(frozen=True)
class EvaluationConfig:
    """Policy checkpoint evaluation settings."""

    checkpoint_path: str = "outputs/policy.pt"
    seed: int | None = None
    episodes: int = 2
    output_path: str | None = None

    def __post_init__(self) -> None:
        _require_path_str(self.checkpoint_path, "evaluation.checkpoint_path")
        if self.seed is not None:
            _require_int(self.seed, "evaluation.seed")
        _require_int(self.episodes, "evaluation.episodes", minimum=1)
        _require_path_str(self.output_path, "evaluation.output_path", allow_none=True)


@dataclass(frozen=True)
class ExperimentConfig:
    """Top-level configuration unifying simulation, RL training, and evaluation."""

    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    cosmology: CosmologyConfig = field(default_factory=CosmologyConfig)
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ExperimentConfig:
        """Build and validate an ExperimentConfig from a nested dictionary."""
        if not isinstance(raw, dict):
            raise ValueError("Configuration root must be a table/mapping.")

        section_schemas: dict[str, type[Any]] = {
            "runtime": RuntimeConfig,
            "cosmology": CosmologyConfig,
            "simulation": SimulationConfig,
            "environment": EnvironmentConfig,
            "policy": PolicyConfig,
            "ppo": PPOConfig,
            "training": TrainingConfig,
            "evaluation": EvaluationConfig,
        }
        _check_unknown_keys("root", raw, set(section_schemas))

        parsed = {name: _extract_section(raw, name, schema) for name, schema in section_schemas.items()}
        env_data = parsed["environment"]
        if env_data.get("reward_every") == "terminal":
            env_data["reward_every"] = None

        simulation = SimulationConfig(**parsed["simulation"])
        env_data.setdefault("a_initial", simulation.a_initial)
        env_data.setdefault("a_final", simulation.a_final)
        if env_data["a_initial"] != simulation.a_initial or env_data["a_final"] != simulation.a_final:
            raise ValueError("simulation and environment must share the same a_initial and a_final bounds.")

        return cls(
            runtime=RuntimeConfig(**parsed["runtime"]),
            cosmology=CosmologyConfig(**parsed["cosmology"]),
            simulation=simulation,
            environment=EnvironmentConfig(**env_data),
            policy=PolicyConfig(**parsed["policy"]),
            ppo=PPOConfig(**parsed["ppo"]),
            training=TrainingConfig(**parsed["training"]),
            evaluation=EvaluationConfig(**parsed["evaluation"]),
        )

    @classmethod
    def from_file(cls, path: str | Path) -> ExperimentConfig:
        """Load an ExperimentConfig from a .toml or .json file."""
        config_path = Path(path)
        if not config_path.is_file():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
        suffix = config_path.suffix.lower()
        if suffix == ".toml":
            with config_path.open("rb") as stream:
                data = tomllib.load(stream)
        elif suffix == ".json":
            with config_path.open("r", encoding="utf-8") as stream:
                data = json.load(stream)
        else:
            raise ValueError(f"Unsupported configuration format {suffix!r}; expected '.toml' or '.json'.")
        return cls.from_dict(data)

    def to_dict(self) -> dict[str, Any]:
        """Convert to a plain nested dictionary suitable for serialization."""
        data = asdict(self)
        data["environment"]["actions"] = list(self.environment.actions)
        return data

    def to_toml(self) -> str:
        """Render a readable, self-documented TOML representation."""
        env = self.environment
        sim = self.simulation
        pol = self.policy
        ppo = self.ppo
        trn = self.training
        evl = self.evaluation
        cos = self.cosmology

        reward_line = (
            'reward_every = "terminal"  # "terminal" for terminal-only reward, or positive integer N'
            if env.reward_every is None
            else f"reward_every = {env.reward_every}"
        )
        sim_output_line = (
            '# output_path = "outputs/snapshot.pt"'
            if sim.output_path is None
            else f'output_path = "{sim.output_path}"'
        )
        eval_seed_line = (
            "# seed = 0  # omit to continue from checkpoint next_seed"
            if evl.seed is None
            else f"seed = {evl.seed}"
        )
        step_cost_line = (
            "# step_cost = 0.0002  # set to use a soft cost and max_steps"
            if env.step_cost is None
            else f"step_cost = {env.step_cost:g}"
        )
        eval_output_line = (
            '# output_path = "outputs/evaluation.csv"'
            if evl.output_path is None
            else f'output_path = "{evl.output_path}"'
        )
        actions_literal = ", ".join(f"{step:g}" for step in env.actions)

        return "\n".join(
            [
                "# CosmoRL experiment configuration",
                "",
                "[runtime]",
                f'device = "{self.runtime.device}"  # "auto" | "cpu" | "cuda"',
                f"threads = {self.runtime.threads}",
                "",
                "[cosmology]",
                f"h = {cos.h:g}",
                f"omega_b = {cos.omega_b:g}",
                f"omega_cdm = {cos.omega_cdm:g}",
                f"scalar_amplitude = {cos.scalar_amplitude:g}",
                f"scalar_index = {cos.scalar_index:g}",
                "",
                "[simulation]",
                f"grid_size = {sim.grid_size}",
                f"particle_size = {sim.resolved_particle_size}",
                f"box_mpc = {sim.box_mpc:g}",
                f"a_initial = {sim.a_initial:g}",
                f"a_final = {sim.a_final:g}",
                f"steps = {sim.steps}",
                f"seed = {sim.seed}",
                sim_output_line,
                "",
                "[environment]",
                f"budget = {env.budget}",
                f"reference_steps = {env.reference_steps}",
                f"actions = [{actions_literal}]",
                f"density_scale = {env.density_scale:g}",
                f"power_scale = {env.power_scale:g}",
                f"normalize_inputs = {_fmt_bool(env.normalize_inputs)}",
                step_cost_line,
                f"max_steps = {env.max_steps}",
                f"progress_reward = {env.progress_reward:g}",
                reward_line,
                "",
                "[policy]",
                f"channels = {pol.channels}",
                f"kernel_size = {pol.kernel_size}",
                f"conv_layers = {pol.conv_layers}",
                f"residual = {_fmt_bool(pol.residual)}",
                f"layer_normalization = {_fmt_bool(pol.layer_normalization)}",
                f"hidden_dim = {pol.hidden_dim}",
                f"head_hidden_dims = {list(pol.head_hidden_dims)}",
                "",
                "[ppo]",
                f"learning_rate = {ppo.learning_rate:g}",
                f"epochs = {ppo.epochs}",
                f"minibatch_size = {ppo.minibatch_size}",
                f"clip_ratio = {ppo.clip_ratio:g}",
                f"value_coef = {ppo.value_coef:g}",
                f"entropy_coef = {ppo.entropy_coef:g}",
                f"gae_lambda = {ppo.gae_lambda:g}",
                f"max_grad_norm = {ppo.max_grad_norm:g}",
                f"decision_steps_only = {_fmt_bool(ppo.decision_steps_only)}",
                "",
                "[training]",
                f"seed = {trn.seed}",
                f"updates = {trn.updates}",
                f"episodes_per_update = {trn.episodes_per_update}",
                f"attempts_per_seed = {trn.attempts_per_seed}",
                f"offload_observations = {_fmt_bool(trn.offload_observations)}",
                f'output_path = "{trn.output_path}"',
                "",
                "[evaluation]",
                f'checkpoint_path = "{evl.checkpoint_path}"',
                eval_seed_line,
                f"episodes = {evl.episodes}",
                eval_output_line,
                "",
            ]
        )


def load_config(path: str | Path | None = None) -> ExperimentConfig:
    """Load an ExperimentConfig from disk, or return defaults when path is None."""
    if path is None:
        return ExperimentConfig()
    return ExperimentConfig.from_file(path)


def write_default_config(path: str | Path, config: ExperimentConfig | None = None) -> Path:
    """Write a commented TOML configuration file to disk."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    rendered = (config or ExperimentConfig()).to_toml()
    target.write_text(rendered, encoding="utf-8")
    return target
