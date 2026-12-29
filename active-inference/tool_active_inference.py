import logging
import sys
import os
import json
from datetime import datetime
from pathlib import Path
from typing import Optional

# Add parent directory to Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import Dict, Any, Tuple
import numpy as np
from scipy.special import softmax

from tool_component import ToolComponent
import models
from active_inference_utils import ActiveInferenceUtils

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path(__file__).resolve().with_name("agent-active-inference.yaml")

class ActiveInferenceTool(ToolComponent):
    """
    Active Inference POMDP tool for action-perception cycles in discrete time and state spaces.
    Performs exact Bayesian belief updating via softmax(-state_energy) and
    expected-free-energy action selection.

    The implementation follows the mathematical framework from:
    Friston, K., et al. (2017). Active Inference: A Process Theory. Neural Computation, 29(1), 1-49.
    
    Attributes:
        n_states (int): Number of discrete states in the POMDP
        n_observations (int): Number of possible observations
        n_actions (int): Number of possible actions
        A (np.ndarray): Likelihood matrix mapping states to observations
        B (np.ndarray): Transition matrix defining state dynamics under actions
        C (np.ndarray): Prior preferences over observations
        D (np.ndarray): Initial state beliefs
        beliefs (np.ndarray): Current belief distribution over states
        prev_action (int): Previously selected action
    """

    def __init__(self, config_path: Optional[str] = None):
        self._tool_info = models.ToolInfoModel(
            name="tool.active_inference",
            purpose="Performs Active Inference for a discrete environment",
            description="Updates beliefs and selects actions for the configured discrete model",
            module="tools.brodagroupsoftware.active_inference.tool"
        )

        self._tool_parameters = {}
        self._load_parameters()

        self.monitoring_enabled = True

        configuration_path = config_path or str(DEFAULT_CONFIG_PATH)
        config = ActiveInferenceUtils.load_configuration(configuration_path)
        self._initialize_model(ActiveInferenceUtils.parameters_from_configuration(config))

    def info(self) -> models.ToolInfoModel:
        """Return tool information."""
        return self._tool_info

    def add_parameter(self, parameter: models.ToolParameterModel):
        """Add a parameter to the tool."""
        self._tool_parameters[parameter.name] = parameter

    def parameters(self) -> Dict[str, models.ToolParameterModel]:
        """Return tool parameters."""
        return self._tool_parameters

    def _validate_parameters(self, parameters: Dict[str, Any]) -> None:
        """Validate input parameters for consistency and correctness."""
        required_params = ["n_states", "n_observations", "n_actions",
                         "likelihood_matrix", "transition_matrix",
                         "preferences", "initial_beliefs"]

        # Check for required parameters
        for param in required_params:
            if param not in parameters:
                raise ValueError(f"Missing required parameter: {param}")

        for dim in ("n_states", "n_observations", "n_actions"):
            value = parameters[dim]
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0:
                raise ValueError(f"Invalid dimension for {dim}: {value}")

        if "action_names" in parameters:
            ActiveInferenceUtils.validate_action_names(parameters["action_names"], parameters["n_actions"])

        # Validate probability distributions
        matrices = {
            "likelihood_matrix": (parameters["likelihood_matrix"], (parameters["n_observations"], parameters["n_states"])),
            "transition_matrix": (parameters["transition_matrix"], (parameters["n_states"], parameters["n_states"], parameters["n_actions"])),
            "preferences": (parameters["preferences"], (parameters["n_observations"],)),
            "initial_beliefs": (parameters["initial_beliefs"], (parameters["n_states"],)),
        }
        if parameters.get("habit_matrix") is not None:
            matrices["habit_matrix"] = (parameters["habit_matrix"], (parameters["n_actions"],))

        for name, (matrix, shape) in matrices.items():
            matrix = np.asarray(matrix, dtype=float)
            if matrix.shape != shape:
                raise ValueError(f"Invalid shape for {name}: expected {shape}, got {matrix.shape}")

            if not np.all(np.isfinite(matrix)):
                raise ValueError(f"{name} contains non-finite values")

            if name == "preferences":
                continue

            if np.any(matrix < 0):
                raise ValueError(f"{name} contains negative values")

            if name == "habit_matrix":
                if matrix.sum() <= 0:
                    raise ValueError("habit_matrix must have a positive sum")
                continue

            if not np.allclose(matrix.sum(axis=0), 1.0, rtol=1e-5, atol=1e-8):
                axis_name = "observation" if name == "likelihood_matrix" else "first state"
                raise ValueError(f"{name} must contain valid probability distributions (sum to 1 along {axis_name} axis)")

    def _load_parameters(self):
        """Load required parameters."""
        observation = models.ToolParameterModel(
            name="observation",
            type="integer",
            description="Zero-based integer observation index for the configured model",
            required=True
        )
        self.add_parameter(observation)

    def _initialize_model(self, parameters: Dict[str, Any]):
        """Initialize the Active Inference model with given parameters."""
        # Validate parameters first
        self._validate_parameters(parameters)
        
        self.n_states = parameters["n_states"]
        self.n_observations = parameters["n_observations"]
        self.n_actions = parameters["n_actions"]
        if "action_names" in parameters:
            self.action_mapping = list(parameters["action_names"])
        elif self.n_actions == 3:
            self.action_mapping = ["Decrease", "Stay", "Increase"]
        else:
            self.action_mapping = [f"Action {index}" for index in range(self.n_actions)]
        
        # Convert matrices to numpy arrays and ensure proper shapes
        self.A = np.array(parameters["likelihood_matrix"])
        self.B = np.array(parameters["transition_matrix"])
        self.C = np.array(parameters["preferences"])
        self.D = np.array(parameters["initial_beliefs"])
        
        # Initialize habit matrix (E) with uniform distribution if not provided
        if parameters.get("habit_matrix") is not None:
            self.E = np.asarray(parameters["habit_matrix"], dtype=float)
            # Normalize to ensure it sums to 1
            self.E = self.E / self.E.sum()
        else:
            self.E = np.ones(self.n_actions) / self.n_actions
        
        # Initialize beliefs and policy prior
        self.beliefs = self.D.copy()
        self.policy_prior = self.E.copy()
        self.prev_action = None
        
        # Reset history and monitoring metrics
        self.belief_history = [self.beliefs.copy()]
        self.action_history = []
        self.state_energy_history = []
        self.policy_prior_history = [self.policy_prior.copy()]
        self.metrics = ActiveInferenceUtils.setup_monitoring()

    def _compute_state_energy(self, observation: int) -> np.ndarray:
        """
        Compute the per-state energy score used for belief updating.
        
        The score is the negative log joint:
        energy(s) = -ln P(o|s) - ln P(s)
        where:
        - P(o|s) is the likelihood from matrix A
        - P(s) is the prior from previous beliefs or initial beliefs D
        
        This per-state score is not the scalar variational free energy.
        A softmax over the negated score produces the exact Bayes posterior.
        
        Args:
            observation: Current observation index
            
        Returns:
            energy: Negative log-joint score for each possible state
        """
        # Compute likelihood term: -ln P(o|s)
        log_likelihood = np.log(self.A[observation, :] + 1e-16)
        energy_likelihood = -log_likelihood  # Negative log likelihood
        
        # Compute prior term: -ln P(s)
        if self.prev_action is not None:
            prior = self.B[:, :, self.prev_action] @ self.beliefs
            log_prior = np.log(prior + 1e-16)
        else:
            log_prior = np.log(self.D + 1e-16)
        energy_prior = -log_prior  # Negative log prior
            
        # Total state energy score
        energy = energy_likelihood + energy_prior
        
        # Log for monitoring
        logger.debug(
            f"Energy likelihood: {energy_likelihood.mean():.4f}, "
            f"Energy prior: {energy_prior.mean():.4f}, "
            f"Total energy: {energy.mean():.4f}"
        )
        
        return energy

    def _update_beliefs(self, observation: int):
        """
        Update beliefs with the exact Bayes posterior from the state energy score.
        
        Uses a softmax over the negative score:
        P(s|o) ∝ exp(-energy(s))
        """
        # Store prior beliefs before update
        belief_prior = self.beliefs.copy()
        
        # Compute the state energy score and update beliefs
        energy = self._compute_state_energy(observation)
        self.beliefs = softmax(-energy)  # Bayes posterior
        
        # Store history
        self.belief_history.append(self.beliefs.copy())
        self.state_energy_history.append(float(energy.mean()))
        
        return belief_prior, energy

    def _compute_expected_free_energy(self) -> np.ndarray:
        """
        Compute the expected-free-energy action score.
        
        The implemented score combines:
        G = -state_entropy_change + pragmatic_value
        where:
        1. State entropy change: predicted state entropy minus current state
           entropy. This is an exploration heuristic that does not use the
           observation model A; it is not the mutual information I(s;o|a)
           (expected information gain).
        2. Pragmatic value: KL divergence between the predicted observation
           distribution and the normalized preference distribution.
        
        Returns:
            Expected free energy for each possible action
        """
        G = np.zeros(self.n_actions)
        state_entropy_change = np.zeros(self.n_actions)
        pragmatic_values = np.zeros(self.n_actions)
        epsilon = 1e-16  # Numerical stability constant
        
        for a in range(self.n_actions):
            # Predicted states under action
            predicted_states = self.B[:, :, a] @ self.beliefs
            
            # Expected observations
            expected_obs = self.A @ predicted_states
            
            # 1. State entropy change (exploration heuristic; not information gain)
            predicted_state_entropy = -(predicted_states * np.log(predicted_states + epsilon)).sum()
            current_entropy = -(self.beliefs * np.log(self.beliefs + epsilon)).sum()
            entropy_change = predicted_state_entropy - current_entropy
            state_entropy_change[a] = entropy_change
            
            # 2. Pragmatic Value (Preference Alignment)
            # KL divergence between expected observations and preferences
            normalized_pref = np.exp(self.C) / (np.exp(self.C).sum() + epsilon)
            pragmatic_value = np.sum(
                expected_obs * (np.log(expected_obs + epsilon) - np.log(normalized_pref + epsilon))
            )
            pragmatic_values[a] = pragmatic_value
            
            # Combine values (subtract the entropy-change heuristic, add pragmatic cost)
            G[a] = -entropy_change + pragmatic_value
        
        # Store values for logging
        self.metrics['state_entropy_change'].append(state_entropy_change.tolist())
        self.metrics['pragmatic_values'].append(pragmatic_values.tolist())
        
        return G

    def _compute_policy_posterior(self, G: np.ndarray, policy_prior: np.ndarray) -> np.ndarray:
        """Combine the habit prior with the action likelihood exactly once.

        Args:
            G: Expected free energy for each action
            policy_prior: Habit distribution over actions before this step

        Returns:
            Normalized policy posterior over actions
        """
        # Convert expected free energy to an action likelihood (lower G = higher probability)
        # Temperature parameter could be made configurable
        temperature = 1.0
        policy_likelihood = softmax(-G / temperature)

        # Bayesian combination in log space for numerical stability
        log_posterior = np.log(policy_prior + 1e-16) + np.log(policy_likelihood + 1e-16)
        return softmax(log_posterior)

    def _update_policy_prior(self, policy_posterior: np.ndarray):
        """
        Update policy prior (habits) from the policy posterior.
        Uses Bayesian updating in log space for numerical stability.

        Args:
            policy_posterior: Policy posterior for the current action
        """
        # Add small noise to prevent complete determinism (optional)
        noise = np.random.dirichlet(np.ones(self.n_actions) * 100)  # High concentration = small noise
        self.policy_prior = 0.99 * policy_posterior + 0.01 * noise

        # Store in history
        self.policy_prior_history.append(self.policy_prior.copy())

    def _select_action(self) -> Tuple[int, np.ndarray]:
        """
        Select action by minimizing expected free energy and updating habits.
        Samples action from policy posterior distribution.

        Returns:
            Tuple containing:
            - Selected action index
            - Policy posterior probabilities
            - Expected free energy
            - Policy prior before update
        """
        # Compute expected free energy
        G = self._compute_expected_free_energy()

        # Store policy prior before update
        policy_prior = self.policy_prior.copy()

        # Combine prior and action likelihood once to form the policy posterior
        policy_posterior = self._compute_policy_posterior(G, policy_prior)

        # Update habits from the posterior for the next step
        self._update_policy_prior(policy_posterior)

        # Sample action from policy posterior
        action = int(np.random.choice(self.n_actions, p=policy_posterior))
        self.action_history.append(action)

        return action, policy_posterior, G, policy_prior

    def get_history(self) -> Dict[str, Any]:
        """
        Get the history of beliefs, actions, state energies, and policy priors.
        
        Returns:
            Dictionary containing historical data
        """
        return {
            "belief_history": [b.tolist() for b in self.belief_history],
            "action_history": self.action_history,
            "state_energy_history": self.state_energy_history,
            "policy_prior_history": [p.tolist() for p in self.policy_prior_history]
        }

    def return_value(self) -> models.ToolReturnValueModel:
        """Define return value structure."""
        return models.ToolReturnValueModel(
            type="dict",
            description="Returns beliefs, selected action, state energy, and history",
            properties={
                "beliefs": {"type": "array", "description": "Current belief distribution over states"},
                "selected_action": {"type": "integer", "description": "Selected action index"},
                "selected_action_name": {"type": "string", "description": "Name of the selected action"},
                "state_energy": {"type": "array", "description": "Per-state negative log-joint score"},
                "expected_free_energy": {"type": "array", "description": "Expected free energy for each action"},
                "policy_prior": {"type": "array", "description": "Current policy prior distribution"},
                "history": {
                    "type": "object",
                    "description": "Historical data of beliefs, actions, state energies, and policy priors"
                }
            }
        )

    async def execute(self, iid: str, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """Execute one step of active inference."""
        try:
            observation = parameters["observation"]
            if isinstance(observation, (bool, np.bool_)) or not isinstance(observation, (int, np.integer)):
                raise ValueError("Observation must be an integer index")
            observation = int(observation)
            if not 0 <= observation < self.n_observations:
                raise ValueError(f"Invalid observation index: {observation}")
            
            # Update beliefs and get intermediate values
            belief_prior, state_energy = self._update_beliefs(observation)
            belief_posterior = self.beliefs.copy()
            
            # Select action and get intermediate values
            action, policy_posterior, G, policy_prior = self._select_action()
            self.prev_action = action
            
            # Get the latest entropy-change and pragmatic values
            latest_entropy_change = (
                self.metrics['state_entropy_change'][-1]
                if self.metrics['state_entropy_change'] else None
            )
            latest_pragmatic = self.metrics['pragmatic_values'][-1] if self.metrics['pragmatic_values'] else None
            
            # Prepare detailed output
            output = {
                "observation": observation,
                "belief_prior": belief_prior.tolist(),
                "belief_posterior": belief_posterior.tolist(),
                "state_energy": state_energy.tolist(),
                "policy_prior": policy_prior.tolist(),
                "policy_posterior": policy_posterior.tolist(),
                "expected_free_energy": G.tolist(),
                "state_entropy_change": latest_entropy_change,
                "pragmatic_values": latest_pragmatic,
                "selected_action": int(action),
                "selected_action_name": self.action_mapping[action],
                "history": self.get_history()
            }
            
            # Log in JSON format
            log_data = {
                "timestamp": datetime.now().isoformat(),
                "level": "INFO",
                "component": "active_inference",
                "iid": iid,
                "observation": observation,
                "belief_prior": [f"{p:.3f}" for p in belief_prior],
                "belief_posterior": [f"{p:.3f}" for p in belief_posterior],
                "state_energy": [f"{e:.3f}" for e in state_energy],
                "policy_prior": [f"{p:.3f}" for p in policy_prior],
                "policy_posterior": [f"{p:.3f}" for p in policy_posterior],
                "expected_free_energy": [f"{g:.3f}" for g in G],
                "state_entropy_change": (
                    [f"{e:.3f}" for e in latest_entropy_change]
                    if latest_entropy_change else None
                ),
                "pragmatic_values": [f"{p:.3f}" for p in latest_pragmatic] if latest_pragmatic else None,
                "selected_action": self.action_mapping[action]
            }
            logger.info(json.dumps(log_data))
            
            return output
            
        except Exception as e:
            error_data = {
                "timestamp": datetime.now().isoformat(),
                "level": "ERROR",
                "component": "active_inference",
                "iid": iid,
                "error": str(e),
                "beliefs": [f"{p:.3f}" for p in self.beliefs] if hasattr(self, 'beliefs') else None
            }
            logger.error(json.dumps(error_data))
            raise

