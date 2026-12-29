import asyncio
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[1]
ACTIVE_INFERENCE = ROOT / "active-inference"
for path in (str(ACTIVE_INFERENCE), str(ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from active_inference_utils import ActiveInferenceUtils
from tool_active_inference import ActiveInferenceTool

CONFIG_PATH = ACTIVE_INFERENCE / "agent-active-inference.yaml"


def default_parameters():
    config = ActiveInferenceUtils.load_configuration(str(CONFIG_PATH))
    return ActiveInferenceUtils.parameters_from_configuration(config)


class AgentInputTests(unittest.TestCase):
    def test_invalid_observations_leave_the_agent_unchanged(self):
        agent = ActiveInferenceTool()
        for observation in (True, False, np.bool_(True), 1.0, 1.5, "1", None, -1, 3):
            with self.subTest(observation=observation), self.assertRaises(ValueError):
                asyncio.run(agent.execute("invalid", {"observation": observation}))
        with self.assertRaises(KeyError):
            asyncio.run(agent.execute("missing", {}))
        self.assertIsNone(agent.prev_action)
        self.assertEqual(agent.action_history, [])
        self.assertEqual(len(agent.belief_history), 1)
        self.assertEqual(len(agent.policy_prior_history), 1)
        np.testing.assert_array_equal(agent.beliefs, agent.D)

    def test_integer_scalars_are_returned_as_python_integers(self):
        agent = ActiveInferenceTool()
        result = asyncio.run(agent.execute("integer", {"observation": np.int64(1)}))
        self.assertIs(type(result["observation"]), int)
        self.assertEqual(result["observation"], 1)
        self.assertEqual(agent.action_mapping, ["Decrease", "Stay", "Increase"])
        self.assertEqual(result["selected_action_name"], agent.action_mapping[result["selected_action"]])

    def test_action_labels_follow_each_model_size(self):
        agent = ActiveInferenceTool()
        for count in (2, 4):
            with self.subTest(count=count):
                parameters = default_parameters()
                parameters["n_actions"] = count
                parameters["transition_matrix"] = np.stack([np.eye(3)] * count, axis=2)
                parameters.pop("habit_matrix")
                agent._initialize_model(parameters)
                expected = [f"Action {index}" for index in range(count)]
                self.assertEqual(agent.action_mapping, expected)
                result = asyncio.run(agent.execute("other-size", {"observation": 0}))
                self.assertEqual(result["selected_action_name"], expected[result["selected_action"]])
                self.assertEqual(len(result["policy_posterior"]), count)


class HabitMatrixTests(unittest.TestCase):
    def test_omitted_habits_default_to_uniform(self):
        agent = ActiveInferenceTool()
        agent.metrics["action_history"].append(99)

        parameters = default_parameters()
        parameters.pop("habit_matrix")
        agent._initialize_model(parameters)

        np.testing.assert_allclose(agent.E, np.full(3, 1 / 3))
        np.testing.assert_allclose(agent.policy_prior, np.full(3, 1 / 3))
        self.assertEqual(agent.metrics["action_history"], [])

    def test_explicit_habits_are_normalized(self):
        agent = ActiveInferenceTool()
        parameters = default_parameters()
        parameters["habit_matrix"] = [1.0, 1.0, 2.0]
        agent._initialize_model(parameters)

        np.testing.assert_allclose(agent.E, [0.25, 0.25, 0.5])
        np.testing.assert_allclose(agent.policy_prior, [0.25, 0.25, 0.5])
        np.testing.assert_allclose(agent.policy_prior_history[0], [0.25, 0.25, 0.5])

    def test_invalid_habits_raise_value_error(self):
        agent = ActiveInferenceTool()
        base = default_parameters()
        invalid_habits = [
            [1.0, 2.0],
            [-1.0, 1.0, 1.0],
            [0.0, 0.0, 0.0],
            [np.nan, 1.0, 1.0],
        ]
        for habits in invalid_habits:
            with self.subTest(habits=habits):
                parameters = dict(base)
                parameters["habit_matrix"] = habits
                with self.assertRaises(ValueError):
                    agent._initialize_model(parameters)


class PragmaticValueTests(unittest.TestCase):
    def test_pragmatic_value_matches_kl_divergence(self):
        agent = ActiveInferenceTool()
        agent._compute_expected_free_energy()

        preferences = np.exp(agent.C)
        preferences /= preferences.sum()
        for action in range(agent.n_actions):
            expected_obs = agent.A @ (agent.B[:, :, action] @ agent.beliefs)
            expected = np.sum(
                expected_obs * (np.log(expected_obs + 1e-16) - np.log(preferences + 1e-16))
            )
            np.testing.assert_allclose(agent.metrics["pragmatic_values"][0][action], expected)

        self.assertTrue(np.all(np.isfinite(agent.metrics["pragmatic_values"][0])))

    def test_cross_entropy_and_kl_rank_actions_differently(self):
        agent = ActiveInferenceTool()
        preferences = np.array([0.4, 0.59, 0.01])
        transition = np.zeros((3, 3, 3))
        transition[:, :, 0] = np.eye(3)
        transition[:, :, 1] = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ])
        transition[:, :, 2] = np.eye(3)
        likelihood = np.array([
            [1.0, 0.0, 1 / 3],
            [0.0, 0.8, 1 / 3],
            [0.0, 0.2, 1 / 3],
        ])
        agent._initialize_model({
            "n_states": 3,
            "n_observations": 3,
            "n_actions": 3,
            "likelihood_matrix": likelihood,
            "transition_matrix": transition,
            "preferences": np.log(preferences),
            "initial_beliefs": [1.0, 0.0, 0.0],
        })

        agent._compute_expected_free_energy()
        pragmatic = np.asarray(agent.metrics["pragmatic_values"][0])

        expected_obs = [
            likelihood @ (transition[:, :, action] @ agent.beliefs)
            for action in range(2)
        ]
        cross_entropy = [
            -(observation * np.log(preferences)).sum() for observation in expected_obs
        ]

        # Cross-entropy favors action 0 while the KL divergence favors action 1.
        self.assertLess(cross_entropy[0], cross_entropy[1])
        self.assertLess(pragmatic[1], pragmatic[0])

    def test_zero_probability_entries_stay_finite(self):
        agent = ActiveInferenceTool()
        agent._initialize_model({
            "n_states": 2,
            "n_observations": 2,
            "n_actions": 2,
            "likelihood_matrix": np.eye(2),
            "transition_matrix": np.stack([np.eye(2), np.eye(2)], axis=2),
            "preferences": [0.0, 0.0],
            "initial_beliefs": [1.0, 0.0],
        })

        agent._compute_expected_free_energy()
        self.assertTrue(np.all(np.isfinite(agent.metrics["pragmatic_values"][0])))


class StateEnergyTests(unittest.TestCase):
    def test_state_energy_is_negative_log_joint(self):
        agent = ActiveInferenceTool()
        observation = 1
        energy = agent._compute_state_energy(observation)

        expected = -np.log(agent.A[observation, :]) - np.log(agent.D)
        np.testing.assert_allclose(energy, expected)
        np.testing.assert_allclose(softmax(-energy), [1 / 6, 2 / 3, 1 / 6])

    def test_execute_reports_state_energy_not_variational_free_energy(self):
        agent = ActiveInferenceTool()
        result = asyncio.run(agent.execute("test", {"observation": 1}))

        self.assertIn("state_energy", result)
        self.assertNotIn("variational_free_energy", result)
        self.assertIn("state_energy_history", result["history"])
        self.assertEqual(len(result["history"]["state_energy_history"]), 1)


class StateEntropyChangeTests(unittest.TestCase):
    def test_state_entropy_change_matches_entropy_difference(self):
        agent = ActiveInferenceTool()
        agent._compute_expected_free_energy()

        expected = []
        for action in range(agent.n_actions):
            predicted = agent.B[:, :, action] @ agent.beliefs
            predicted_entropy = -(predicted * np.log(predicted + 1e-16)).sum()
            current_entropy = -(agent.beliefs * np.log(agent.beliefs + 1e-16)).sum()
            expected.append(predicted_entropy - current_entropy)

        np.testing.assert_allclose(
            agent.metrics["state_entropy_change"][0], expected
        )

    def test_state_entropy_change_is_independent_of_observation_model(self):
        agent = ActiveInferenceTool()
        permuted = ActiveInferenceTool()
        permuted.A = np.roll(permuted.A, 1, axis=0)

        agent._compute_expected_free_energy()
        permuted._compute_expected_free_energy()

        np.testing.assert_allclose(
            agent.metrics["state_entropy_change"][0],
            permuted.metrics["state_entropy_change"][0],
        )

    def test_execute_reports_state_entropy_change(self):
        agent = ActiveInferenceTool()
        result = asyncio.run(agent.execute("test", {"observation": 1}))

        self.assertIn("state_entropy_change", result)
        self.assertNotIn("epistemic_values", result)


class PolicyUpdateTests(unittest.TestCase):
    def test_policy_posterior_combines_prior_and_likelihood_once(self):
        agent = ActiveInferenceTool()
        prior = np.array([0.7, 0.2, 0.1])
        expected_free_energy = np.array([0.0, 2.0, 1.0])
        likelihood = softmax(-expected_free_energy)

        posterior = agent._compute_policy_posterior(expected_free_energy, prior)
        expected = prior * likelihood
        expected /= expected.sum()
        np.testing.assert_allclose(posterior, expected)

        double_counted = prior * likelihood**2
        double_counted /= double_counted.sum()
        self.assertFalse(np.allclose(posterior, double_counted))

    def test_select_action_samples_from_single_application_posterior(self):
        agent = ActiveInferenceTool()
        prior = np.array([0.7, 0.2, 0.1])
        expected_free_energy = np.array([0.0, 2.0, 1.0])
        agent.policy_prior = prior.copy()
        agent._compute_expected_free_energy = lambda: expected_free_energy

        np.random.seed(0)
        action, posterior, _, recorded_prior = agent._select_action()

        expected = prior * softmax(-expected_free_energy)
        expected /= expected.sum()
        np.testing.assert_allclose(posterior, expected)
        np.testing.assert_allclose(recorded_prior, prior)
        self.assertEqual(agent.action_history[-1], action)


if __name__ == "__main__":
    unittest.main()
