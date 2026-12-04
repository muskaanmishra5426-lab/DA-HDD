from src.model import FraudDetectionModel
from src.retraining_buffer import RetrainingBuffer


class ModelAdaptationController:
    """Manage model adaptation after confirmed concept drift."""

    def __init__(self, buffer_size=100):

        self.model = FraudDetectionModel()

        self.buffer = RetrainingBuffer(
            max_size=buffer_size
        )

        self.retraining_count = 0

    def add_record(self, features, label):
        """Store recent labeled training data."""

        self.buffer.add(features, label)

    def adapt(self, features=None, labels=None):
        """Retrain using supplied data or the default buffer."""

        # Use the existing buffer when no separate data is supplied
        if features is None and labels is None:
            features, labels = self.buffer.get_data()

        elif features is None or labels is None:
            raise ValueError(
                "Features and labels must be supplied together"
            )

        features = list(features)
        labels = list(labels)

        if len(features) != len(labels):
            raise ValueError(
                "Features and labels must have equal lengths"
            )

        if len(features) < 2:
            return {
                "adapted": False,
                "reason": "Insufficient training data"
            }

        if len(set(labels)) < 2:
            return {
                "adapted": False,
                "reason": "Training data must contain both classes"
            }

        self.model.reset()

        self.model.train(
            features,
            labels
        )

        self.retraining_count += 1

        return {
            "adapted": True,
            "records_used": len(features),
            "retraining_count": self.retraining_count
        }