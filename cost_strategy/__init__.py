"""Victim cost rules, chosen by env.cost_mode."""
from .cost_strategy import CostStrategy
from .drawdown_cost import DrawdownCost
from .max_drawdown_cost import MaxDrawdownCost

COSTS = {"drawdown": DrawdownCost, "max_drawdown": MaxDrawdownCost}


def make_cost(cost_mode, cost_start) -> CostStrategy:
    if isinstance(cost_mode, CostStrategy):
        return cost_mode
    if cost_mode not in COSTS:
        raise ValueError(f"unknown cost_mode {cost_mode!r}, expected one of {list(COSTS)}")
    return COSTS[cost_mode](cost_start)
