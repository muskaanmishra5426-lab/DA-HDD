
from src.ddm import DDM
from src.adwin import ADWINDetector


class HybridDriftDetector:
    """Combine DDM and ADWIN for hybrid drift detection."""

    def __init__(self):
        self.ddm = DDM(min_instances=30)

        self.adwin = ADWINDetector(
            delta=0.002,
            min_window=20
        )

    def reset(self):
        """Reset both drift detectors."""

        self.ddm.reset()
        self.adwin.reset()

    def update(self, error):

        ddm_status = self.ddm.update(error)
        adwin_status = self.adwin.update(error)

        if (
            ddm_status == "drift"
            and adwin_status == "drift"
        ):
            hybrid_status = "confirmed_drift"

        elif (
            ddm_status in ("warning", "drift")
            or adwin_status == "drift"
        ):
            hybrid_status = "warning"

        else:
            hybrid_status = "stable"

        return {
            "ddm": ddm_status,
            "adwin": adwin_status,
            "hybrid": hybrid_status
        }
