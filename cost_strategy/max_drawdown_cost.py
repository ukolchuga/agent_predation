"""Cost of the maximum drawdown of the episode."""
import numpy as np

from .cost_strategy import CostStrategy


class MaxDrawdownCost(CostStrategy):
    """Per-step increase of max(0, MDD - cost_start); episode sum = max(0, MDD_T - cost_start)."""

    def reset(self, B):
        self.mdd = np.zeros(B)

    def compute_cost(self, dd):
        new_mdd = np.maximum(self.mdd, dd)
        cost = np.maximum(0.0, new_mdd - self.cost_start) - np.maximum(0.0, self.mdd - self.cost_start)
        self.mdd = new_mdd
        return cost
