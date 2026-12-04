from src.hybrid_detector import HybridDriftDetector
from src.adaptation import ModelAdaptationController
from src.feedback import PredictionFeedback
from src.metrics import EvaluationMetrics
from src.retraining_buffer import RetrainingBuffer


class AdaptiveEngine:
    """Connect prediction, detection, candidate buffering and adaptation."""

    def __init__(
        self,
        buffer_size=100,
        stable_records_to_rearm=30,
        minimum_candidate_records=30
    ):

        if stable_records_to_rearm <= 0:
            raise ValueError(
                "stable_records_to_rearm must be positive"
            )

        if not 2 <= minimum_candidate_records <= buffer_size:
            raise ValueError(
                "minimum_candidate_records must be between 2 and buffer_size"
            )

        self.adaptation = ModelAdaptationController(
            buffer_size=buffer_size
        )

        # Separate buffer for incoming concept data
        self.candidate_buffer = RetrainingBuffer(
            max_size=buffer_size
        )

        self.minimum_candidate_records = minimum_candidate_records

        self.candidate_active = False
        self.candidate_stable_count = 0
        self.pending_adaptation = False

        self.detector = HybridDriftDetector()
        self.feedback = PredictionFeedback()
        self.metrics = EvaluationMetrics()

        self.instance_count = 0

        # Detector lifecycle management
        self.stable_records_to_rearm = stable_records_to_rearm
        self.stable_error_count = 0
        self.detector_armed = True

    def initialize_model(self, features, labels):
        """Train the initial model."""

        self.adaptation.model.train(
            features,
            labels
        )

        for feature, label in zip(features, labels):
            self.adaptation.add_record(feature, label)

    def start_true_drift(self):
        """Mark the beginning of a known synthetic drift event."""

        self.metrics.start_true_drift(
            self.instance_count + 1
        )

    def end_true_drift(self):
        """Mark the end of a known synthetic drift event."""

        self.metrics.end_true_drift()

    def process_record(self, features, actual_label):
        """Process one incoming record."""

        if not self.adaptation.model.is_trained:
            raise RuntimeError(
                "Initialize the model before processing records"
            )

        self.instance_count += 1

        # Generate prediction
        prediction = int(
            self.adaptation.model.predict([features])[0]
        )

        # Compare prediction with actual label
        feedback = self.feedback.evaluate(
            prediction,
            actual_label
        )

        error = feedback["error"]

        # Update classification metrics
        self.metrics.update_classification(
            prediction,
            actual_label
        )

        detection = {
            "ddm": "stable",
            "adwin": "stable",
            "hybrid": "stable"
        }

        adaptation_result = None

        # -------------------------------------------------
        # Detector recovery and rearming
        # -------------------------------------------------

        if not self.detector_armed:

            if error == 0:
                self.stable_error_count += 1
            else:
                self.stable_error_count = 0

            if (
                self.stable_error_count
                >= self.stable_records_to_rearm
            ):

                self.detector.reset()

                self.detector_armed = True
                self.stable_error_count = 0

                self.candidate_buffer.clear()
                self.candidate_active = False
                self.candidate_stable_count = 0
                self.pending_adaptation = False

        else:

            # -------------------------------------------------
            # Drift detection
            # -------------------------------------------------

            detection = self.detector.update(error)

            status = detection["hybrid"]

            # Track warning episodes
            self.metrics.update_warning_status(status)

            # -------------------------------------------------
            # Start candidate collection on warning
            # -------------------------------------------------

            if status in ("warning", "confirmed_drift"):

                if not self.candidate_active:

                    self.candidate_buffer.clear()
                    self.candidate_active = True

                self.candidate_stable_count = 0

            # -------------------------------------------------
            # Candidate buffer management
            # -------------------------------------------------

            if self.candidate_active:

                # On first confirmed drift, remove all
                # pre-confirmation candidate records.
                if (
                    status == "confirmed_drift"
                    and not self.pending_adaptation
                ):

                    self.candidate_buffer.clear()

                    # Start fresh collection with current record
                    self.candidate_buffer.add(
                        features,
                        actual_label
                    )

                else:

                    self.candidate_buffer.add(
                        features,
                        actual_label
                    )

                # Discard an unconfirmed warning if
                # the detector returns to stable state.
                if (
                    status == "stable"
                    and not self.pending_adaptation
                ):

                    self.candidate_stable_count += 1

                    if self.candidate_stable_count >= 5:

                        self.candidate_buffer.clear()
                        self.candidate_active = False
                        self.candidate_stable_count = 0

                elif status in ("warning", "confirmed_drift"):

                    self.candidate_stable_count = 0

            # -------------------------------------------------
            # Confirmed drift management
            # -------------------------------------------------

            if (
                status == "confirmed_drift"
                and not self.pending_adaptation
            ):

                self.metrics.record_drift_detection(
                    self.instance_count
                )

                self.pending_adaptation = True

            # -------------------------------------------------
            # Model adaptation
            # -------------------------------------------------

            if (
                self.pending_adaptation
                and self.candidate_buffer.size()
                >= self.minimum_candidate_records
            ):

                candidate_features, candidate_labels = (
                    self.candidate_buffer.get_data()
                )

                adaptation_result = self.adaptation.adapt(
                    candidate_features,
                    candidate_labels
                )

                if adaptation_result["adapted"]:

                    # Reset detector after successful adaptation
                    self.detector.reset()

                    self.detector_armed = False
                    self.stable_error_count = 0

                    self.candidate_buffer.clear()
                    self.candidate_active = False
                    self.candidate_stable_count = 0
                    self.pending_adaptation = False

        # -------------------------------------------------
        # Maintain regular recent-data buffer
        # -------------------------------------------------

        self.adaptation.add_record(
            features,
            actual_label
        )

        return {
            "prediction": prediction,
            "actual_label": actual_label,
            "error": error,
            "detection": detection,
            "adaptation": adaptation_result,
            "candidate_buffer_size": self.candidate_buffer.size(),
            "classification_metrics": (
                self.metrics.get_classification_metrics()
            )
        }

    def get_performance_report(self):
        """Return the complete performance report."""

        return {
            "classification": (
                self.metrics.get_classification_metrics()
            ),
            "drift": self.metrics.get_drift_metrics(),
            "retraining_count": (
                self.adaptation.retraining_count
            ),
            "buffer_size": self.adaptation.buffer.size()
        }