"""Interface of a victim cost rule."""


class CostStrategy:
    """Victim cost rule; drawdown below cost_start is free."""
    def __init__(self, cost_start):
        self.cost_start = cost_start

    def reset(self, B):
        """Start of B new episodes. Strategies with memory (e.g. a running maximum) clear it here."""

    def compute_cost(self, dd):
        """drawdown (B,) -> cost of this step (B,)."""
        raise NotImplementedError
