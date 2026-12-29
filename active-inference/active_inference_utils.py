"""
Active Inference Utilities Module

Provides shared functionality and helper methods for Active Inference components.
"""

import logging
import yaml
from typing import Dict, List
import numpy as np

logger = logging.getLogger(__name__)

class ActiveInferenceUtils:
    """Utility class for Active Inference operations"""
    
    @staticmethod
    def load_configuration(config_path: str) -> Dict:
        """Load and validate configuration from YAML file"""
        try:
            with open(config_path) as f:
                config = yaml.safe_load(f)
            if not isinstance(config, dict):
                raise ValueError("Configuration must be a YAML mapping")
            ActiveInferenceUtils.validate_configuration(config)
            return config
        except Exception as e:
            logger.error(f"Configuration loading failed: {e}")
            raise

    @staticmethod
    def validate_configuration(config: Dict) -> None:
        """Validate configuration structure and values"""
        required_sections = ['model', 'visualization', 'logging']
        for section in required_sections:
            if section not in config:
                raise ValueError(f"Missing configuration section: {section}")

        # Validate model dimensions
        model = config.get('model', {})
        dimensions = model.get('dimensions', {})
        for dim in ['n_states', 'n_observations', 'n_actions']:
            if dim not in dimensions or not isinstance(dimensions[dim], int) or dimensions[dim] <= 0:
                raise ValueError(f"Invalid {dim} in configuration")

        ActiveInferenceUtils.parameters_from_configuration(config)

    @staticmethod
    def parameters_from_configuration(config: Dict) -> Dict:
        """Extract validated agent parameters from a loaded configuration."""
        model = config.get('model', {})
        dimensions = model.get('dimensions', {})
        parameters = {
            'n_states': dimensions['n_states'],
            'n_observations': dimensions['n_observations'],
            'n_actions': dimensions['n_actions'],
            'likelihood_matrix': np.asarray(model['likelihood_matrix'], dtype=float),
            'transition_matrix': np.stack(
                [np.asarray(matrix, dtype=float) for matrix in model['transition_matrix']],
                axis=2,
            ),
            'preferences': np.asarray(model['preferences'], dtype=float),
            'initial_beliefs': np.asarray(model['initial_beliefs'], dtype=float),
        }
        if "action_names" in model:
            ActiveInferenceUtils.validate_action_names(model["action_names"], dimensions["n_actions"])
            parameters["action_names"] = list(model["action_names"])
        if 'initial_habits' in model:
            parameters['habit_matrix'] = np.asarray(model['initial_habits'], dtype=float)
        ActiveInferenceUtils.validate_matrices(parameters, dimensions)
        return parameters

    @staticmethod
    def validate_action_names(names: object, n_actions: int) -> None:
        """Require one unambiguous name for each transition matrix."""
        if (
            not isinstance(names, list)
            or len(names) != n_actions
            or any(not isinstance(name, str) or not name.strip() for name in names)
            or len(set(names)) != n_actions
        ):
            raise ValueError("action_names must contain one distinct nonblank string per action")

    @staticmethod
    def validate_matrices(matrices: Dict[str, np.ndarray], dimensions: Dict[str, int]) -> None:
        """Validate matrix shapes and probability distributions.

        ``transition_matrix`` uses the runtime layout
        ``B[next_state, current_state, action]``, so each column over the
        next-state axis must sum to one.
        """
        n_states = dimensions['n_states']
        n_observations = dimensions['n_observations']
        n_actions = dimensions['n_actions']

        # Check likelihood matrix P(o|s): columns over states sum to 1
        likelihood = np.asarray(matrices['likelihood_matrix'], dtype=float)
        if likelihood.shape != (n_observations, n_states):
            raise ValueError(f"Invalid likelihood matrix shape: {likelihood.shape}")
        if not np.all(np.isfinite(likelihood)) or np.any(likelihood < 0):
            raise ValueError("Likelihood matrix must contain finite non-negative values")
        if not np.allclose(likelihood.sum(axis=0), 1):
            raise ValueError("Likelihood matrix columns must sum to 1")

        # Check transition matrix B[next_state, current_state, action]
        transition = np.asarray(matrices['transition_matrix'], dtype=float)
        if transition.shape != (n_states, n_states, n_actions):
            raise ValueError(f"Invalid transition matrix shape: {transition.shape}")
        if not np.all(np.isfinite(transition)) or np.any(transition < 0):
            raise ValueError("Transition matrix must contain finite non-negative values")
        if not np.allclose(transition.sum(axis=0), 1):
            raise ValueError("Transition matrix columns over the next-state axis must sum to 1")

        # Check preferences
        preferences = np.asarray(matrices['preferences'], dtype=float)
        if preferences.shape != (n_observations,):
            raise ValueError(f"Invalid preferences shape: {preferences.shape}")
        if not np.all(np.isfinite(preferences)):
            raise ValueError("Preferences must contain finite values")

        # Check initial beliefs
        initial_beliefs = np.asarray(matrices['initial_beliefs'], dtype=float)
        if initial_beliefs.shape != (n_states,):
            raise ValueError(f"Invalid initial beliefs shape: {initial_beliefs.shape}")
        if not np.all(np.isfinite(initial_beliefs)) or np.any(initial_beliefs < 0):
            raise ValueError("Initial beliefs must contain finite non-negative values")
        if not np.isclose(initial_beliefs.sum(), 1):
            raise ValueError("Initial beliefs must sum to 1")

        # Check optional habit matrix
        if 'habit_matrix' in matrices:
            habits = np.asarray(matrices['habit_matrix'], dtype=float)
            if habits.shape != (n_actions,):
                raise ValueError(f"Invalid habit matrix shape: {habits.shape}")
            if not np.all(np.isfinite(habits)) or np.any(habits < 0):
                raise ValueError("Habit matrix must contain finite non-negative values")
            if habits.sum() <= 0:
                raise ValueError("Habit matrix must have a positive sum")

    @staticmethod
    def initialize_logging(config: Dict) -> None:
        """Initialize logging based on configuration"""
        log_config = config.get('logging', {})
        logging.basicConfig(
            level=getattr(logging, log_config.get('level', 'INFO')),
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )

    @staticmethod
    def ensure_valid_distribution(dist: np.ndarray, axis: int = -1) -> np.ndarray:
        """Ensure array is a valid probability distribution"""
        # Add small epsilon to avoid log(0)
        eps = 1e-12
        dist = np.clip(dist, eps, None)
        # Normalize
        return dist / dist.sum(axis=axis, keepdims=True)

    @staticmethod
    def compute_entropy(dist: np.ndarray, axis: int = -1) -> np.ndarray:
        """Compute entropy of probability distribution"""
        return -np.sum(dist * np.log(dist + 1e-12), axis=axis)

    @staticmethod
    def softmax(x: np.ndarray, temperature: float = 1.0) -> np.ndarray:
        """Compute softmax with temperature"""
        x = x / temperature
        exp_x = np.exp(x - np.max(x))  # Subtract max for numerical stability
        return exp_x / exp_x.sum()

    @staticmethod
    def setup_monitoring() -> Dict[str, List]:
        """Initialize monitoring metrics and history tracking.
        
        Returns:
            Dict containing empty lists for tracking various metrics:
            - belief_history: List of belief states over time
            - action_history: List of selected actions
            - state_energy_history: List of mean negative log-joint scores
            - policy_prior_history: List of policy priors
            - observation_history: List of observations
            - state_history: List of true states (if available)
            - state_entropy_change: List of predicted-minus-current state entropy values
            - pragmatic_values: List of pragmatic values for each action
        """
        return {
            'belief_history': [],
            'action_history': [],
            'state_energy_history': [],
            'policy_prior_history': [],
            'observation_history': [],
            'state_history': [],
            'state_entropy_change': [],
            'pragmatic_values': []
        }