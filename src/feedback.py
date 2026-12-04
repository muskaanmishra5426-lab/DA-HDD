
class PredictionFeedback:
    """Compare model predictions with actual labels."""

    def evaluate(self, prediction, actual_label):

        error = int(prediction != actual_label)

        return {
            "prediction": int(prediction),
            "actual_label": int(actual_label),
            "error": error
        }
