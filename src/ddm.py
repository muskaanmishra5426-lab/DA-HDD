
import math


class DDM:
    """Drift Detection Method prototype."""

    def __init__(self, min_instances=30):
        self.min_instances = min_instances
        self.reset()

    def reset(self):
        """Reset all historical detection statistics."""

        self.n = 0
        self.error_sum = 0

        self.p_min = float("inf")
        self.s_min = float("inf")

    def update(self, error):

        if error not in (0, 1):
            raise ValueError("Error must be either 0 or 1")

        self.n += 1
        self.error_sum += error

        if self.n < self.min_instances:
            return "stable"

        p = self.error_sum / self.n

        s = math.sqrt(
            p * (1 - p) / self.n
        )

        if p + s < self.p_min + self.s_min:
            self.p_min = p
            self.s_min = s

        if p + s > self.p_min + 3 * self.s_min:
            return "drift"

        if p + s > self.p_min + 2 * self.s_min:
            return "warning"

        return "stable"
