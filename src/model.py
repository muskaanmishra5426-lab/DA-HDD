from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler


class FraudDetectionModel:
    """Online machine learning model for fraud detection."""

    def __init__(self):
        self.reset()

    def reset(self):
        """Initialize a fresh model and scaler."""

        self.scaler = StandardScaler()

        self.model = SGDClassifier(
            loss="log_loss",
            learning_rate="constant",
            eta0=0.01,
            alpha=0.0001,
            random_state=42
        )

        self.is_trained = False

    def train(self, features, labels):
        """Scale features and train incrementally."""

        if len(features) == 0:
            raise ValueError("Training features cannot be empty")

        if len(features) != len(labels):
            raise ValueError(
                "Features and labels must have equal lengths"
            )

        if not self.is_trained:

            self.scaler.fit(features)

            scaled_features = self.scaler.transform(
                features
            )

            self.model.partial_fit(
                scaled_features,
                labels,
                classes=[0, 1]
            )

            self.is_trained = True

        else:

            scaled_features = self.scaler.transform(
                features
            )

            self.model.partial_fit(
                scaled_features,
                labels
            )

    def predict(self, features):
        """Predict using scaled features."""

        if not self.is_trained:
            raise RuntimeError(
                "Model has not been trained yet"
            )

        scaled_features = self.scaler.transform(
            features
        )

        return self.model.predict(scaled_features)