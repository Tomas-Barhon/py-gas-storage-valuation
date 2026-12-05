"""Scale rewards seen by SAC without changing physical environment P&L."""

import math

from stable_baselines3.common.vec_env.base_vec_env import (
    VecEnv,
    VecEnvObs,
    VecEnvStepReturn,
    VecEnvWrapper,
)


class FixedRewardScale(VecEnvWrapper):
    """Return training rewards in EUR per MWh of working-gas capacity.

    Keep the environment and its Monitor inside this wrapper: both its
    ``info`` ledger and recorded episode returns remain in unscaled EUR.
    An evaluation wrapper with ``reward_unit_eur=1`` reports raw EUR too.
    """

    def __init__(self, venv: VecEnv, *, reward_unit_eur: float) -> None:
        if not math.isfinite(reward_unit_eur) or reward_unit_eur <= 0:
            raise ValueError("Reward unit must be positive and finite.")
        super().__init__(venv)
        self.reward_unit_eur = reward_unit_eur

    def reset(self) -> VecEnvObs:
        return self.venv.reset()

    def step_wait(self) -> VecEnvStepReturn:
        observations, rewards, dones, infos = self.venv.step_wait()
        return observations, rewards / self.reward_unit_eur, dones, infos
