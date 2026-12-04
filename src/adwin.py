
import math


class ADWINDetector:
    """
    Pure Python adaptive-window drift detector prototype.
    """

    def __init__(self, delta=0.002, min_window=20):
        if not 0 < delta < 1:
            raise ValueError("delta must be between 0 and 1")

        if min_window < 2:
            raise ValueError("min_window must be at least 2")

        self.delta = delta
        self.min_window = min_window
        self.reset()

    def reset(self):
        """Clear the detector's historical window."""
        self.window = []

    def update(self, value):
        if value not in (0, 1):
            raise ValueError("Value must be either 0 or 1")

        self.window.append(value)

        drift_detected = False

        while len(self.window) >= 2 * self.min_window:

            n = len(self.window)
            detected_cut = None

            for cut in range(
                self.min_window,
                n - self.min_window + 1
            ):
                old_window = self.window[:cut]
                new_window = self.window[cut:]

                n0 = len(old_window)
                n1 = len(new_window)

                mean0 = sum(old_window) / n0
                mean1 = sum(new_window) / n1

                epsilon = math.sqrt(
                    0.5
                    * math.log(4 * math.log2(n) / self.delta)
                    * (1 / n0 + 1 / n1)
                )

                if abs(mean0 - mean1) > epsilon:
                    detected_cut = cut
                    break

            if detected_cut is None:
                break

            self.window = self.window[detected_cut:]
            drift_detected = True

        return "drift" if drift_detected else "stable"
