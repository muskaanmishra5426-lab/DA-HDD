class EvaluationMetrics:
    """Calculate classification and drift detection metrics."""

    def __init__(self):

        self.tp = 0
        self.tn = 0
        self.fp = 0
        self.fn = 0

        self.false_alarms = 0
        self.missed_drifts = 0
        self.detection_delays = []

        self.active_drift_start = None
        self.drift_detected = False

        # Warning episode tracking
        self.warning_active = False
        self.true_warning_episodes = 0
        self.false_warning_episodes = 0

    def update_classification(self, prediction, actual):

        if prediction not in (0, 1) or actual not in (0, 1):
            raise ValueError(
                "Prediction and actual must be 0 or 1"
            )

        if prediction == 1 and actual == 1:
            self.tp += 1

        elif prediction == 0 and actual == 0:
            self.tn += 1

        elif prediction == 1 and actual == 0:
            self.fp += 1

        else:
            self.fn += 1

    def update_warning_status(self, status):
        """Count consecutive warning signals as one episode."""

        is_warning = status == "warning"

        if is_warning and not self.warning_active:

            if self.active_drift_start is not None:
                self.true_warning_episodes += 1

            else:
                self.false_warning_episodes += 1

        self.warning_active = is_warning

    def start_true_drift(self, instance):

        if self.active_drift_start is not None:
            raise RuntimeError(
                "A drift event is already active"
            )

        self.active_drift_start = instance
        self.drift_detected = False

    def record_drift_detection(self, instance):

        if self.active_drift_start is None:
            self.false_alarms += 1
            return

        if not self.drift_detected:

            delay = instance - self.active_drift_start

            self.detection_delays.append(delay)
            self.drift_detected = True

    def end_true_drift(self):

        if self.active_drift_start is None:
            raise RuntimeError(
                "No active drift event"
            )

        if not self.drift_detected:
            self.missed_drifts += 1

        self.active_drift_start = None
        self.drift_detected = False

    def get_classification_metrics(self):

        total = self.tp + self.tn + self.fp + self.fn

        accuracy = (
            (self.tp + self.tn) / total if total else 0
        )

        precision = (
            self.tp / (self.tp + self.fp)
            if self.tp + self.fp else 0
        )

        recall = (
            self.tp / (self.tp + self.fn)
            if self.tp + self.fn else 0
        )

        f1_score = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0
        )

        false_positive_rate = (
            self.fp / (self.fp + self.tn)
            if self.fp + self.tn else 0
        )

        return {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1_score,
            "false_positive_rate": false_positive_rate
        }

    def get_drift_metrics(self):

        detected = len(self.detection_delays)

        total_events = detected + self.missed_drifts

        precision = (
            detected / (detected + self.false_alarms)
            if detected + self.false_alarms else 0
        )

        recall = (
            detected / total_events
            if total_events else 0
        )

        average_delay = (
            sum(self.detection_delays) / detected
            if detected else 0
        )

        return {
            "detected_drifts": detected,
            "false_alarms": self.false_alarms,
            "missed_drifts": self.missed_drifts,
            "drift_precision": precision,
            "drift_recall": recall,
            "average_detection_delay": average_delay,
            "true_warning_episodes": self.true_warning_episodes,
            "false_warning_episodes": self.false_warning_episodes,
            "total_warning_episodes": (
                self.true_warning_episodes
                + self.false_warning_episodes
            )
        }