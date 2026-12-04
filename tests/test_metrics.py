
from src.metrics import EvaluationMetrics

metrics = EvaluationMetrics()

print("Starting Evaluation Metrics Test...\n")

# Classification test
predictions = [1, 0, 1, 0, 1, 0, 1, 0]
actual_labels = [1, 0, 0, 0, 1, 1, 1, 0]

for prediction, actual in zip(predictions, actual_labels):
    metrics.update_classification(prediction, actual)

print("Classification Metrics:")
for name, value in metrics.get_classification_metrics().items():
    print(f"{name}: {value:.4f}")

# Drift detection test
print("\nDrift Detection Metrics:")

metrics.start_true_drift(100)
metrics.record_drift_detection(110)
metrics.end_true_drift()

metrics.start_true_drift(200)
metrics.end_true_drift()

metrics.record_drift_detection(300)

for name, value in metrics.get_drift_metrics().items():
    print(f"{name}: {value}")

print("\nEvaluation Metrics Test Completed.")
