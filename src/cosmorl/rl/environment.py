"""Adaptive KDK time-stepping environment with per-step cost penalty."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from math import ceil, exp, log, sqrt, tau

import numpy as np
import torch
from torch import Tensor

from ..config import EnvironmentConfig
from ..physics.cosmology import InitialConditions
from ..physics.pm import Integrator, ParticleState, fixed_targets

OBSERVATION_SCALARS = 8


@dataclass(frozen=True)
class FieldErrors:
    """Band-limited Fourier-space field, power-spectrum, and cross-correlation diagnostics.

    Attributes:
        density: Mean-squared relative Fourier density error inside the comparison band.
        power: Mean-squared relative shell power-spectrum error across valid k-shells.
        correlation: Mean Fourier cross-correlation coefficient across valid k-shells.
    """

    density: float
    power: float
    correlation: float

    @property
    def density_rms_pct(self) -> float:
        """Relative density-field RMS error in percent."""
        return 100.0 * sqrt(self.density)

    @property
    def power_rms_pct(self) -> float:
        """Shell power-spectrum relative RMSE in percent."""
        return 100.0 * sqrt(self.power)

    def loss(self, config: EnvironmentConfig) -> float:
        """Compute bounded composite loss in [0, 1]."""
        density_term = self.density / (self.density + config.density_scale)
        power_term = self.power / (self.power + config.power_scale)
        return 0.5 * (density_term + power_term)


class FieldComparison:
    """Band-limited Fourier-space comparison between a candidate field and reference."""

    def __init__(self, q_squared: Tensor, mesh_size: int, particle_size: int) -> None:
        mode = q_squared.sqrt() / tau
        cutoff = 0.3 * min(mesh_size, particle_size) / 2.0
        self.indices = ((mode > 0) & (mode <= cutoff)).flatten().nonzero().flatten()
        if self.indices.numel() == 0:
            raise ValueError("The comparison band is empty. Increase grid_size and particle_size.")

        selected_modes = mode.flatten()[self.indices]
        self.bins = (selected_modes + 1e-12).floor().long() - 1
        # Only kz = 0 is self-conjugate within this sub-Nyquist band.
        kz = self.indices.remainder(mesh_size // 2 + 1)
        self.weights = 2.0 - (kz == 0).to(mode.dtype)
        self.counts = torch.bincount(self.bins, weights=self.weights, minlength=int(cutoff))
        self.valid_bins = (self.counts > 0).nonzero().flatten()

    def spectrum(self, delta: Tensor) -> Tensor:
        """Extract forward-normalized R2C Fourier coefficients inside the comparison band."""
        return torch.fft.rfftn(delta.contiguous(), norm="forward").flatten()[self.indices]

    def shell_average(self, values: Tensor) -> Tensor:
        """Compute conjugate-weighted spherical shell averages over valid wave-number bins."""
        summed = torch.zeros_like(self.counts).scatter_add_(0, self.bins, self.weights * values)
        return summed[self.valid_bins] / self.counts[self.valid_bins]

    def compare(self, spectrum: Tensor, reference: Tensor) -> FieldErrors:
        """Evaluate relative density error, shell power-spectrum error, and mean cross-correlation."""
        reference_energy = reference.abs().square()
        energy = spectrum.abs().square()
        eps = torch.finfo(spectrum.real.dtype).eps

        e_delta = torch.dot(self.weights, (spectrum - reference).abs().square())
        e_delta = e_delta / (torch.dot(self.weights, reference_energy) + eps)

        p_ref = self.shell_average(reference_energy)
        p = self.shell_average(energy)
        e_power = ((p - p_ref) / (p_ref + eps)).square().mean()

        cross = self.shell_average((spectrum * reference.conj()).real)
        correlation = (cross / (p * p_ref).sqrt().clamp_min(eps)).clamp(-1.0, 1.0).mean()
        return FieldErrors(*torch.stack((e_delta, e_power, correlation)).tolist())


@dataclass(frozen=True)
class ObservationScales:
    """Field RMS curves fitted once on training reference trajectories."""

    log_a: tuple[float, ...]
    log_density_rms: tuple[float, ...]
    log_momentum_rms: tuple[float, ...]

    def at(self, a: float) -> tuple[float, float]:
        log_a = log(a)
        return (
            exp(np.interp(log_a, self.log_a, self.log_density_rms)),
            exp(np.interp(log_a, self.log_a, self.log_momentum_rms)),
        )


@dataclass(frozen=True)
class Observation:
    """Grid-deposited physical fields and global scalar context."""

    fields: Tensor
    scalars: Tensor


@dataclass(frozen=True)
class Transition:
    """Result of one environment step."""

    observation: Observation | None
    reward: float
    errors: FieldErrors | None = None


class TimeStepEnvironment:
    """RL environment for choosing adaptive KDK log-scale-factor steps."""

    def __init__(
        self,
        integrator: Integrator,
        initial: InitialConditions,
        config: EnvironmentConfig,
        *,
        observation_scales: ObservationScales | None = None,
    ) -> None:
        self.integrator = integrator
        self.initial = initial
        self.config = config
        self.observation_scales = observation_scales

        mesh = integrator.mesh
        self.comparison = FieldComparison(mesh.q_squared, mesh.size, initial.shape[0])
        self._reference_targets = tuple(fixed_targets(config.a_initial, config.a_final, config.reference_steps))
        self._log_interval = log(config.a_final / config.a_initial)
        self._reference_log_step = self._log_interval / config.reference_steps

        self.initial_state: ParticleState | None = None
        self.state: ParticleState | None = None
        self.steps_used = 0
        self._reference_anchor: ParticleState | None = None
        self._reference_index = 0
        self._reference_seed: int | None = None
        self._final_reference: Tensor | None = None
        self._scored_loss = 0.0

    @torch.no_grad()
    def calibrate_observations(self, seeds: range) -> None:
        """Fit shared density and momentum RMS at up to nine reference times."""
        if not seeds:
            raise ValueError("Observation calibration requires at least one training seed.")
        targets = (self.config.a_initial, *self._reference_targets)
        intervals = min(8, len(self._reference_targets))
        indices = tuple(round(i * len(self._reference_targets) / intervals) for i in range(intervals + 1))
        energies = {i: (0.0, 0.0) for i in indices}

        for seed in seeds:
            state = self.integrator.initialize(targets[0], *self.initial.sample(seed))
            for i, target in enumerate(targets):
                if i:
                    state = self.integrator.step(state, target)
                if i in energies:
                    density, momentum = torch.stack((
                        state.delta.square().mean(),
                        self._momentum_grid(state).square_().mean(),
                    )).tolist()
                    sum_density, sum_momentum = energies[i]
                    energies[i] = (sum_density + density, sum_momentum + momentum)
            del state

        # Log-space interpolation preserves positive scales across the evolution.
        self.observation_scales = ObservationScales(
            log_a=tuple(log(targets[i]) for i in indices),
            log_density_rms=tuple(0.5 * log(max(energies[i][0] / len(seeds), 1e-24)) for i in indices),
            log_momentum_rms=tuple(0.5 * log(max(energies[i][1] / len(seeds), 1e-24)) for i in indices),
        )

    @torch.no_grad()
    def reset(self, seed: int) -> Observation:
        """Reset to the requested initial realization and return its observation."""
        if self._reference_seed != seed:
            self.initial_state = self.integrator.initialize(self.config.a_initial, *self.initial.sample(seed))
            self._final_reference = None
            self._reference_seed = seed
        self._reference_anchor = self.initial_state
        self._reference_index = 0
        self._scored_loss = 0.0
        self.state = self.initial_state
        self.steps_used = 0
        return self.observe(self.state)

    def _momentum_grid(self, state: ParticleState) -> Tensor:
        mesh = self.integrator.mesh
        return mesh.deposit(state.stencil, state.momentum) * (mesh.size**3 / len(state.momentum))

    def _planning_features(self, a: float) -> tuple[float, float]:
        interval = log(self.config.a_final / a)
        progress = 1.0 - interval / self._log_interval
        return progress, interval

    def _physical_features(self, state: ParticleState, fields: Tensor) -> Tensor:
        density = fields[0]
        momentum_norm = torch.linalg.vector_norm(fields[1:], dim=0)
        # Use the same first kick and drift factors as the integrator, measured in mesh cells.
        target = min(self.config.a_final, state.a * exp(self._reference_log_step))
        drift = self.integrator.background.time_factor(state.a, target, kind="drift")
        kick = self.integrator.background.time_factor(state.a, 0.5 * (state.a + target), kind="kick")
        rank = ceil(0.95 * len(state.momentum))
        drift_tail = torch.linalg.vector_norm(state.momentum, dim=-1).kthvalue(rank).values
        kick_tail = torch.linalg.vector_norm(state.force, dim=-1).kthvalue(rank).values
        cell_drift = self.integrator.mesh.size * drift
        return torch.stack((
            density.square().mean().sqrt(),
            density.amax(),
            momentum_norm.square().mean().sqrt(),
            momentum_norm.amax(),
            cell_drift * drift_tail,
            cell_drift * kick * kick_tail,
        )).clamp_min(1e-12).log().to(fields)

    def observe(self, state: ParticleState) -> Observation:
        """Build the 4-channel (density + momentum) grid observation and scalar context."""
        fields = torch.cat((state.delta.unsqueeze(0), self._momentum_grid(state))).float()
        scalars = torch.cat((fields.new_tensor(self._planning_features(state.a)), self._physical_features(state, fields)))
        if self.config.normalize_inputs:
            if self.observation_scales is None:
                raise RuntimeError("Calibrated observation scales are required to normalize inputs.")
            density_rms, momentum_rms = self.observation_scales.at(state.a)
            fields[0].div_(density_rms)
            fields[1:].div_(momentum_rms)
        return Observation(fields=fields, scalars=scalars)

    @torch.no_grad()
    def step(self, action: int) -> Transition:
        """Advance the PM integrator by one selected discrete step size."""
        if self.state is None:
            raise RuntimeError("Reset the environment before stepping.")
        if not (0 <= action < len(self.config.actions)):
            raise ValueError(f"Action index {action} out of range for {len(self.config.actions)} actions.")

        a = self.state.a
        step_size = self.config.actions[action]
        remaining_interval = log(self.config.a_final / a)
        target = self.config.a_final if step_size >= remaining_interval - 1e-12 else a * exp(step_size)

        self.steps_used += 1
        reward = -self.config.step_cost
        try:
            state = self.integrator.step(self.state, target)
        except FloatingPointError:
            return self._finish(reward - self._progress_at(a))

        reward += self._progress_at(state.a) - self._progress_at(a)
        if state.a == self.config.a_final:
            return self._finish(reward, self.errors(state))

        if self.steps_used >= self.config.max_steps:
            return self._finish(reward - self._progress_at(state.a))

        self.state = state
        interval = self.config.reward_every
        if interval is not None and self.steps_used % interval == 0:
            errors = self.errors(state)
            return Transition(self.observe(state), reward + self._reward(errors.loss(self.config)), errors)
        return Transition(self.observe(state), reward)

    def errors(self, state: ParticleState) -> FieldErrors:
        """Compare a particle state against the high-resolution reference trajectory at state.a."""
        return self.comparison.compare(self.comparison.spectrum(state.delta), self._reference_spectrum(state.a))

    def _reward(self, loss: float) -> float:
        reward = self._scored_loss - loss
        self._scored_loss = loss
        return reward

    def _progress_at(self, a: float) -> float:
        return self.config.progress_reward * log(a / self.config.a_initial) / self._log_interval

    def _finish(self, reward: float, errors: FieldErrors | None = None) -> Transition:
        self.state = None
        loss = 2.0 if errors is None else errors.loss(self.config)
        return Transition(None, reward + self._reward(loss), errors)

    def _reference_spectrum(self, a: float) -> Tensor:
        if a == self.config.a_final and self._final_reference is not None:
            return self._final_reference

        end = bisect_right(self._reference_targets, a)
        if end < self._reference_index:
            anchor, start = self.initial_state, 0
        else:
            anchor, start = self._reference_anchor, self._reference_index

        for target in self._reference_targets[start:end]:
            anchor = self.integrator.step(anchor, target)
        if end >= self._reference_index:
            self._reference_anchor, self._reference_index = anchor, end

        # Probe the exact requested scale factor without mutating the fixed reference trajectory.
        reference = anchor if a == anchor.a else self.integrator.step(anchor, a)
        spectrum = self.comparison.spectrum(reference.delta)
        if a == self.config.a_final:
            self._final_reference = spectrum
        return spectrum
