from typing import Protocol

import numpy as np


class BaseForwardSimulator(Protocol):
    """
    Base class for price simulators.
    """

    def batch_simulate_forward(self, n_paths: int) -> np.ndarray:
        """Return paths, optionally pairing observed and settled curves."""
        raise NotImplementedError(
            "This method should be implemented by subclasses."
        )

    def calibrate(
        self,
        historical_data: np.ndarray,
        *,
        price_levels: np.ndarray | None = None,
        trading_months: np.ndarray | None = None,
        trading_dates: np.ndarray | None = None,
    ) -> None:
        """Calibrate the model parameters based on historical data."""
        raise NotImplementedError(
            "This method should be implemented by subclasses."
        )

    @classmethod
    def from_calibrated_parameters(
        cls, params: dict
    ) -> "BaseForwardSimulator":
        """Create an instance of the simulator from calibrated parameters."""
        raise NotImplementedError(
            "This method should be implemented by subclasses."
        )

    def to_calibrated_parameters(self) -> dict:
        """Return the fitted parameters for serialization."""
        raise NotImplementedError(
            "This method should be implemented by subclasses."
        )
