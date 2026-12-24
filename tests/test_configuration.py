import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
ACTIVE_INFERENCE = ROOT / "active-inference"
for path in (str(ACTIVE_INFERENCE), str(ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from active_inference_utils import ActiveInferenceUtils
from tool_active_inference import ActiveInferenceTool

CONFIG_PATH = ACTIVE_INFERENCE / "agent-active-inference.yaml"


class ConfigurationTests(unittest.TestCase):
    def test_shipped_configuration_loads(self):
        config = ActiveInferenceUtils.load_configuration(str(CONFIG_PATH))
        params = ActiveInferenceUtils.parameters_from_configuration(config)

        self.assertEqual(params["n_states"], 3)
        self.assertEqual(params["n_observations"], 3)
        self.assertEqual(params["n_actions"], 3)
        np.testing.assert_allclose(params["likelihood_matrix"].sum(axis=0), 1)
        np.testing.assert_allclose(params["transition_matrix"].sum(axis=0), 1)
        np.testing.assert_allclose(params["initial_beliefs"].sum(), 1)
        np.testing.assert_allclose(params["habit_matrix"].sum(), 1)

    def test_default_agent_uses_shipped_configuration(self):
        config = ActiveInferenceUtils.load_configuration(str(CONFIG_PATH))
        params = ActiveInferenceUtils.parameters_from_configuration(config)
        agent = ActiveInferenceTool()

        np.testing.assert_allclose(agent.A, params["likelihood_matrix"])
        np.testing.assert_allclose(agent.B, params["transition_matrix"])
        np.testing.assert_allclose(agent.C, params["preferences"])
        np.testing.assert_allclose(agent.D, params["initial_beliefs"])
        np.testing.assert_allclose(agent.E, params["habit_matrix"])

    def test_temporary_configuration_edit_reaches_agent(self):
        config = ActiveInferenceUtils.load_configuration(str(CONFIG_PATH))
        config["model"]["preferences"] = [0.0, 5.0, 0.0]
        config["model"]["initial_habits"] = [1.0, 1.0, 8.0]

        with tempfile.TemporaryDirectory() as tmpdir:
            config_file = Path(tmpdir) / "agent.yaml"
            config_file.write_text(yaml.safe_dump(config))
            agent = ActiveInferenceTool(config_path=str(config_file))

        np.testing.assert_allclose(agent.C, [0.0, 5.0, 0.0])
        np.testing.assert_allclose(agent.E, [0.1, 0.1, 0.8])
        np.testing.assert_allclose(agent.policy_prior, [0.1, 0.1, 0.8])

    def test_invalid_likelihood_orientation_is_rejected(self):
        config = ActiveInferenceUtils.load_configuration(str(CONFIG_PATH))
        config["model"]["likelihood_matrix"] = (
            np.asarray(config["model"]["likelihood_matrix"]).T.tolist()
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            config_file = Path(tmpdir) / "agent.yaml"
            config_file.write_text(yaml.safe_dump(config))
            with self.assertRaises(ValueError):
                ActiveInferenceUtils.load_configuration(str(config_file))

    def test_invalid_transition_orientation_is_rejected(self):
        config = ActiveInferenceUtils.load_configuration(str(CONFIG_PATH))
        transition = np.asarray(config["model"]["transition_matrix"])
        config["model"]["transition_matrix"] = [
            matrix.T.tolist() for matrix in transition
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            config_file = Path(tmpdir) / "agent.yaml"
            config_file.write_text(yaml.safe_dump(config))
            with self.assertRaises(ValueError):
                ActiveInferenceUtils.load_configuration(str(config_file))


if __name__ == "__main__":
    unittest.main()
