"""Fixed observation units for both SAC actor and critic networks."""

import math

import gymnasium as gym
import torch
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class GasStorageObservationScaler(BaseFeaturesExtractor):
    """Scale the existing flat observation without modifying the environment.

    Observation layout: seasonality (2), inventory (MWh), cumulative P&L
    (EUR), then one forward price (EUR/MWh) and hedge position (MWh) per
    delivery month. The reference price is fixed before training and saved
    with the policy, rather than fitted on evaluation paths.
    """

    inverse_scales: torch.Tensor

    def __init__(
        self,
        observation_space: gym.Space,
        *,
        capacity_mwh: float,
        reference_price_eur_per_mwh: float,
    ) -> None:
        if not isinstance(observation_space, gym.spaces.Box):
            raise TypeError("Expected a flat Box observation space.")
        shape = observation_space.shape
        if len(shape) != 1 or shape[0] <= 4 or (shape[0] - 4) % 2:
            raise ValueError(
                "Expected seasonality, inventory, P&L and paired curves."
            )
        if not math.isfinite(capacity_mwh) or capacity_mwh <= 0:
            raise ValueError("Storage capacity must be positive and finite.")
        if (
            not math.isfinite(reference_price_eur_per_mwh)
            or reference_price_eur_per_mwh <= 0
        ):
            raise ValueError("Reference price must be positive and finite.")

        super().__init__(observation_space, features_dim=shape[0])
        months = (shape[0] - 4) // 2
        scales = [
            1.0,
            1.0,
            1.0 / capacity_mwh,
            1.0 / (capacity_mwh * reference_price_eur_per_mwh),
            *([1.0 / reference_price_eur_per_mwh] * months),
            *([1.0 / capacity_mwh] * months),
        ]
        self.register_buffer(
            "inverse_scales", torch.tensor(scales, dtype=torch.float32)
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return observations * self.inverse_scales
