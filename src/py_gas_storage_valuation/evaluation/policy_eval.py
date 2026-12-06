from py_gas_storage_valuation.agents.policy import Policy


class PolicyEvaluator:
    def __init__(self, policy: Policy):
        self.policy = policy

    def evaluate(self, environment):
        """Evaluates policy and returns additional info"""
        raise NotImplementedError("Implement policy evaluation logic")


class PairedPolicyComparator:
    def __init__(
        self,
        evaluator1: PolicyEvaluator,
        evaluator2: PolicyEvaluator,
        size: int = 500,
    ):
        self.evaluator1 = evaluator1
        self.evaluator2 = evaluator2
        self.size = size

    def _evaluate_pair(self, environment1, environment2):
        res_1, hist_1 = self.evaluator1.evaluate(environment1)
        res_2, hist_2 = self.evaluator2.evaluate(environment2)
        return res_1, res_2

    def compare(self, observation1, observation2):
        res_1, res_2 = self._evaluate_pair(observation1, observation2)
        result = None
        return result
