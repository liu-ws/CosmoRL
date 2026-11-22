"""Unit tests for O(3)-equivariant convolutions, RL environment, rewards, and GAE."""

from __future__ import annotations

import math
import unittest
from dataclasses import replace
from unittest.mock import patch

import torch

from cosmorl.config import CosmologyConfig, EnvironmentConfig, PolicyConfig, PPOConfig
from cosmorl.physics import InitialConditions, Integrator, PeriodicMesh
from cosmorl.rl import (
    ActorCritic,
    EquivariantConv3d,
    FieldComparison,
    Observation,
    Rollout,
    TimeStepEnvironment,
    compute_gae,
    update_policy,
)
from cosmorl.rl.environment import OBSERVATION_SCALARS
from cosmorl.workflows import late_fine_targets

CPU = torch.device("cpu")
DTYPE = torch.float64


class EquivariantNetworkTests(unittest.TestCase):
    def test_deep_heads_use_independent_tanh_hidden_layers(self) -> None:
        widths = (64, 64, 32, 32, 16, 16)
        policy = ActorCritic.from_config(5, PolicyConfig(head_hidden_dims=widths))
        for head, outputs in ((policy.actor, 5), (policy.critic, 1)):
            self.assertIsInstance(head, torch.nn.Sequential)
            self.assertEqual([(layer.in_features, layer.out_features) for layer in head[::2]],
                             list(zip((64, *widths), (*widths, outputs), strict=True)))
            self.assertTrue(all(isinstance(layer, torch.nn.Tanh) for layer in head[1::2]))
        self.assertTrue(set(map(id, policy.actor.parameters())).isdisjoint(map(id, policy.critic.parameters())))

    def test_convolution_uses_periodic_diagonal_for_geometric_couplings(self) -> None:
        layer = EquivariantConv3d(1, 1)
        scalar = torch.zeros(1, 4, 4, 4, 1)
        vector = torch.zeros(1, 4, 4, 4, 3, 1)
        axial = torch.zeros_like(vector)
        scalar[0, 3, 3, 0, 0] = 2.0
        vector[0, 3, 3, 0, :, 0] = torch.tensor([1.0, 0.0, 1.0])
        axial[0, 3, 3, 0, :, 0] = torch.tensor([0.0, 0.0, 1.0])
        with torch.no_grad():
            for weight in layer.radial_weights.values():
                weight.zero_()
            for path in ("divergence", "gradient", "polar_projection", "polar_to_axial", "axial_to_polar"):
                layer.radial_weights[path][..., 1] = 12.0  # Gaussian centered at sqrt(2).
            layer.radial_weights["polar"][..., 2] = 4.0  # Restore isotropic part of n n^T.

        scalar_out, vector_out, axial_out = layer(scalar, vector, axial)
        direction = torch.tensor([-1.0, -1.0, 0.0]) / math.sqrt(2.0)
        polar_input = vector[0, 3, 3, 0, :, 0]
        axial_input = axial[0, 3, 3, 0, :, 0]
        dot = direction @ polar_input
        gate = dot.sigmoid()
        torch.testing.assert_close(scalar_out[0, 0, 0, 0, 0], gate * dot)
        torch.testing.assert_close(
            vector_out[0, 0, 0, 0, :, 0],
            gate * ((2.0 + dot) * direction + torch.linalg.cross(direction, axial_input)),
        )
        torch.testing.assert_close(
            axial_out[0, 0, 0, 0, :, 0],
            gate * torch.linalg.cross(direction, polar_input),
        )

    def test_convolution_shares_radial_filter_across_equally_distant_offsets(self) -> None:
        layer = EquivariantConv3d(1, 1, kernel_size=7)
        kernel = layer.build_kernel(input_axial=False, output_axial=True)
        axial_offset = kernel[..., 6, 3, 3]  # (3, 0, 0)
        diagonal_offset = kernel[..., 5, 5, 4]  # (2, 2, 1)
        torch.testing.assert_close(axial_offset[0, 0], diagonal_offset[0, 0])
        direction = torch.tensor([2.0, 2.0, 1.0]) / 3.0
        torch.testing.assert_close(diagonal_offset[0, 1:], axial_offset[0, 1] * direction)

    def test_wide_convolution_preserves_grid_shape_and_o3_symmetries(self) -> None:
        layer = EquivariantConv3d(2, 3, kernel_size=5)
        scalar = torch.randn(1, 6, 6, 6, 2)
        vector = torch.randn(1, 6, 6, 6, 3, 2)
        axial = torch.randn_like(vector)

        def reflect_x(field: torch.Tensor) -> torch.Tensor:
            return field.flip(1).roll(1, dims=2)

        signs = torch.tensor([-1.0, 1.0, 1.0])[:, None]
        outputs = layer(scalar, vector, axial)
        transformed = layer(reflect_x(scalar), reflect_x(vector) * signs, -reflect_x(axial) * signs)
        expected = (reflect_x(outputs[0]), reflect_x(outputs[1]) * signs, -reflect_x(outputs[2]) * signs)
        self.assertEqual(outputs[0].shape, (1, 6, 6, 6, 3))
        for actual, target in zip(transformed, expected, strict=True):
            torch.testing.assert_close(actual, target)

    def test_policy_respects_reflection_and_action_mask(self) -> None:
        fields = torch.randn(1, 4, 3, 3, 3)
        scalars = torch.linspace(0.1, 0.9, OBSERVATION_SCALARS)[None]
        allowed = torch.tensor([[True, False, True, True]])
        reflected = fields.flip(2)
        reflected[:, 1] *= -1
        for depth, residual in ((2, False), (4, True), (1, True)):
            with self.subTest(depth=depth, residual=residual):
                policy = ActorCritic(4, conv_layers=depth, residual=residual)
                original, v_original = policy(fields, scalars, allowed)
                transformed, v_transformed = policy(reflected, scalars, allowed)
                torch.testing.assert_close(original.probs, transformed.probs)
                torch.testing.assert_close(v_original, v_transformed)
                self.assertEqual(original.probs[0, 1].item(), 0.0)

    def test_rotation_and_axis_permutation_preserve_network_symmetries(self) -> None:
        layer = EquivariantConv3d(2, 3)
        scalar = torch.randn(1, 4, 4, 4, 2)
        polar = torch.randn(1, 4, 4, 4, 3, 2)
        axial = torch.randn_like(polar)
        outputs = layer(scalar, polar, axial)

        policy = ActorCritic(4, channels=2, conv_layers=5, residual=True, layer_normalization=True, head_hidden_dims=(32, 16))
        scalars = torch.linspace(0.1, 0.9, OBSERVATION_SCALARS)[None]
        allowed = torch.tensor([[True, False, True, True]])
        fields = torch.cat((scalar[..., :1], polar[..., 0]), dim=-1).movedim(-1, 1)
        original, v_original = policy(fields, scalars, allowed)

        transforms = (
            ("quarter_turn", lambda field: field.rot90(1, dims=(1, 2)), (1, 0, 2), (-1.0, 1.0, 1.0), 1),
            ("swap_xz", lambda field: field.transpose(1, 3), (2, 1, 0), (1.0, 1.0, 1.0), -1),
        )
        for name, spatial, components, signs, determinant in transforms:
            with self.subTest(transform=name):
                component_signs = torch.tensor(signs)[:, None]

                def transform_vector(field: torch.Tensor) -> torch.Tensor:
                    return spatial(field)[..., components, :] * component_signs

                scalar_in, polar_in = spatial(scalar), transform_vector(polar)
                transformed = layer(scalar_in, polar_in, determinant * transform_vector(axial))
                expected = (
                    spatial(outputs[0]),
                    transform_vector(outputs[1]),
                    determinant * transform_vector(outputs[2]),
                )
                for actual, target in zip(transformed, expected, strict=True):
                    torch.testing.assert_close(actual, target)

                fields_in = torch.cat((scalar_in[..., :1], polar_in[..., 0]), dim=-1).movedim(-1, 1)
                distribution, value = policy(fields_in, scalars, allowed)
                torch.testing.assert_close(distribution.probs, original.probs)
                torch.testing.assert_close(value, v_original)

    def test_policy_residual_switch_controls_shortcuts(self) -> None:
        fields = torch.randn(1, 4, 3, 3, 3)
        scalar = fields[:, :1].movedim(1, -1)
        polar = fields[:, 1:].movedim(1, -1).unsqueeze(-1)
        for residual in (False, True):
            with self.subTest(residual=residual):
                policy = ActorCritic(4, channels=2, conv_layers=4, residual=residual)
                self.assertEqual(len(policy.convolutions), 4)
                with torch.no_grad():
                    for layer in policy.convolutions[1:]:
                        for parameter in layer.parameters():
                            parameter.zero_()
                expected = policy.convolutions[0](scalar, polar, return_axial=True)
                if not residual:
                    expected = tuple(torch.zeros_like(field) for field in expected)
                for actual, target in zip(policy.encode(fields), expected, strict=True):
                    torch.testing.assert_close(actual, target)


class EnvironmentAndPPOTests(unittest.TestCase):
    def test_late_fine_baseline_matches_step_count_and_clips_at_end(self) -> None:
        config = EnvironmentConfig(actions=(0.005, 0.01, 0.02, 0.04, 0.08))
        for steps in (1, 38, 48, 100, 120):
            with self.subTest(steps=steps):
                targets = tuple(late_fine_targets(config, steps))
                self.assertEqual(len(targets), steps)
                self.assertEqual(targets[-1], config.a_final)
                advances = [math.log(end / start) for start, end in zip((config.a_initial, *targets), targets)]
                self.assertTrue(all(step > 0 for step in advances))
                if steps == 48:
                    self.assertAlmostEqual(advances[26], 0.08)
                    self.assertAlmostEqual(advances[27], 0.04)

    def test_observation_normalization_uses_shared_reference_rms(self) -> None:
        config = EnvironmentConfig(
            a_initial=0.5, a_final=0.6, budget=5, reference_steps=8, normalize_inputs=True,
        )
        initial = InitialConditions(8, 100.0, config.a_initial, CosmologyConfig(), CPU)
        solver = Integrator(PeriodicMesh(8, initial.background.omega_m, CPU), initial.background)
        environment = TimeStepEnvironment(solver, initial, config)
        raw_environment = TimeStepEnvironment(solver, initial, replace(config, normalize_inputs=False))
        seeds = range(2)
        environment.calibrate_observations(seeds)

        early, late = [], []
        for seed in seeds:
            original = raw_environment.reset(seed)
            normalized = environment.reset(seed)
            self.assertEqual(normalized.scalars.shape, (OBSERVATION_SCALARS,))
            self.assertTrue(torch.isfinite(normalized.scalars).all())
            self.assertTrue(torch.equal(normalized.scalars, original.scalars))
            self.assertTrue(torch.equal(normalized.action_mask, original.action_mask))
            assert environment.observation_scales is not None and environment.initial_state is not None
            density_rms, momentum_rms = environment.observation_scales.at(config.a_initial)
            torch.testing.assert_close(normalized.fields[0], original.fields[0] / density_rms)
            torch.testing.assert_close(normalized.fields[1:], original.fields[1:] / momentum_rms)
            early.append(normalized.fields)
            final = solver.advance_fixed(environment.initial_state, config.a_final, 8)
            late.append(environment.observe(final).fields)

        for observations in (early, late):
            fields = torch.stack(observations)
            torch.testing.assert_close(fields[:, 0].square().mean(), torch.tensor(1.0))
            torch.testing.assert_close(fields[:, 1:].square().mean(), torch.tensor(1.0))

    def test_reward_interval_changes_timing_with_identical_total_and_reference(self) -> None:
        initial = InitialConditions(8, 100.0, 0.5, CosmologyConfig(), CPU)
        solver = Integrator(PeriodicMesh(8, initial.background.omega_m, CPU), initial.background)
        terminal_errors = None
        for interval, scored_steps in ((None, (5,)), (1, (1, 2, 3, 4, 5)), (3, (3, 5)), (5, (5,))):
            with self.subTest(reward_every=interval):
                config = EnvironmentConfig(
                    a_initial=0.5,
                    a_final=0.6,
                    budget=5,
                    reference_steps=13,
                    actions=(0.04,),
                    reward_every=interval,
                )
                environment = TimeStepEnvironment(solver, initial, config)
                environment.reset(seed=13)
                total, last_loss = 0.0, 0.0
                for step in range(1, 6):
                    result = environment.step(0)
                    self.assertEqual(result.observation is None, step == 5)
                    if step in scored_steps:
                        self.assertIsNotNone(result.errors)
                        loss = result.errors.loss(config)
                        self.assertAlmostEqual(result.reward, last_loss - loss)
                        last_loss = loss
                    else:
                        self.assertIsNone(result.errors)
                        self.assertEqual(result.reward, 0.0)
                    total += result.reward
                assert result.errors is not None
                self.assertAlmostEqual(total, -result.errors.loss(config))
                if interval is None:
                    terminal_errors = result.errors
                self.assertEqual(result.errors, terminal_errors)
                assert environment.initial_state is not None
                reference = solver.advance_fixed(environment.initial_state, config.a_final, config.reference_steps)
                torch.testing.assert_close(
                    environment._reference_spectrum(config.a_final),
                    environment.comparison.spectrum(reference.delta),
                )

    def test_dense_rewards_settle_failure_and_reset_between_episodes(self) -> None:
        config = EnvironmentConfig(a_initial=0.5, a_final=0.6, budget=5, reference_steps=13, reward_every=1)
        initial = InitialConditions(8, 100.0, config.a_initial, CosmologyConfig(), CPU)
        solver = Integrator(PeriodicMesh(8, initial.background.omega_m, CPU), initial.background)
        environment = TimeStepEnvironment(solver, initial, config)
        environment.reset(seed=13)
        first = environment.step(0)
        with patch.object(solver, "step", side_effect=FloatingPointError):
            terminal = environment.step(0)
        self.assertIsNone(terminal.observation)
        self.assertIsNone(terminal.errors)
        self.assertAlmostEqual(first.reward + terminal.reward, -2.0)
        environment.reset(seed=13)
        self.assertEqual(environment.step(0).reward, first.reward)

    def test_soft_cost_keeps_choices_until_cap_and_settles_progress(self) -> None:
        config = EnvironmentConfig(
            a_initial=0.5, a_final=0.6, budget=1, reference_steps=8, actions=(0.01, 0.08),
            step_cost=0.002, max_steps=3, progress_reward=0.05, reward_every=1,
        )
        initial = InitialConditions(8, 100.0, config.a_initial, CosmologyConfig(), CPU)
        solver = Integrator(PeriodicMesh(8, initial.background.omega_m, CPU), initial.background)
        environment = TimeStepEnvironment(solver, initial, config)
        for action, completes in ((0, False), (1, True)):
            observation = environment.reset(13)
            self.assertEqual(observation.scalars[2:4].tolist(), [0.0, 0.0])
            total = 0.0
            for step in range(config.max_steps):
                self.assertTrue(observation.action_mask.all())
                result = environment.step(action)
                total += result.reward
                if step < config.max_steps - 1:
                    assert result.observation is not None
                    observation = result.observation
            self.assertIsNone(result.observation)
            self.assertEqual(environment.steps_used, 3)
            self.assertEqual(environment.late_free_steps, 3)
            self.assertEqual(result.errors is not None, completes)
            cost = 3 * config.step_cost
            if result.errors is None:
                self.assertAlmostEqual(total, -2.0 - cost)
            else:
                self.assertAlmostEqual(total, config.progress_reward - result.errors.loss(config) - cost)

    def test_forced_minibatch_leaves_actor_optimizer_state_unchanged(self) -> None:
        policy = ActorCritic(2, channels=2)
        optimizer = torch.optim.Adam(policy.parameters())
        config = PPOConfig(epochs=1, minibatch_size=1)

        def roll(action_mask: torch.Tensor) -> Rollout:
            observation = Observation(torch.randn(4, 3, 3, 3), torch.zeros(OBSERVATION_SCALARS), action_mask)
            action = torch.tensor([0])
            distribution, _ = policy.act(observation)
            return Rollout([observation], action, distribution.log_prob(action).detach(),
                           torch.tensor([0.5]), torch.tensor([10.0]), 0.0)

        update_policy(policy, optimizer, [roll(torch.tensor([True, True]))], config)
        actor = policy.actor.weight.detach().clone()
        actor_step = optimizer.state[policy.actor.weight]["step"].clone()
        critic = policy.critic.weight.detach().clone()
        update_policy(policy, optimizer, [roll(torch.tensor([True, False]))], config)
        torch.testing.assert_close(policy.actor.weight, actor, atol=0, rtol=0)
        torch.testing.assert_close(optimizer.state[policy.actor.weight]["step"], actor_step, atol=0, rtol=0)
        self.assertFalse(torch.equal(policy.critic.weight, critic))

    def test_comparison_recovers_amplitude_and_phase_error(self) -> None:
        mesh = PeriodicMesh(8, 0.3, CPU)
        comparison = FieldComparison(mesh.q_squared, 8, 8)
        phase = math.tau * torch.arange(8, dtype=DTYPE)[:, None, None] / 8
        reference = comparison.spectrum(phase.cos().expand(mesh.shape))
        errors = comparison.compare(-2.0 * reference, reference)
        self.assertAlmostEqual(errors.density, 9.0)
        self.assertAlmostEqual(errors.power, 9.0)
        self.assertAlmostEqual(errors.correlation, -1.0)

    def test_terminal_gae_matches_undiscounted_rewards_at_lambda_one(self) -> None:
        values = torch.tensor([0.2, 0.3, 0.4])
        rewards = torch.tensor([0.0, 0.0, -0.7])
        advantage = compute_gae(values, rewards, gae_lambda=1.0)
        torch.testing.assert_close(advantage, -0.7 - values)


if __name__ == "__main__":
    unittest.main()
