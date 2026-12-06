from abc import ABC, abstractmethod

from py_gas_storage_valuation.agents.rolling_intrinsic import (
    RollingIntrinsicAgent,
)


class Policy(ABC):
    @abstractmethod
    def select_action(self, observation):
        pass


# NOTE: test
class SB3Policy(Policy):
    def __init__(self, model):
        self.model = model

    def select_action(self, observation):
        action, _ = self.model.predict(observation, deterministic=True)
        return action


class RollingIntrinsicPolicy(Policy):
    def __init__(self, storage):
        self.agent = RollingIntrinsicAgent(
            storage=storage,
        )

    def select_action(self, observation):
        raise NotImplementedError("Implement RI wrapper logic")
