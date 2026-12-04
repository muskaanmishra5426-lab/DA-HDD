
from src.adaptive_engine import AdaptiveEngine

engine = AdaptiveEngine(buffer_size=10)

# Initial training data
features = [
    [500.0, 1],
    [8500.0, 1],
    [1200.0, 0],
    [9000.0, 1],
    [300.0, 0],
    [7000.0, 1]
]

labels = [0, 1, 0, 1, 0, 1]

engine.initialize_model(features, labels)

print("Initial Training:", engine.adaptation.model.is_trained)

# Incoming data stream
stream_records = [
    ([600.0, 1], 0),
    ([8200.0, 1], 1),
    ([400.0, 0], 0),
    ([9500.0, 1], 1),
    ([1500.0, 0], 0)
]

print("\nProcessing Stream...")

for record, actual_label in stream_records:
    result = engine.process_record(record, actual_label)

    print(
        "Prediction:", result["prediction"],
        "| Actual:", result["actual_label"],
        "| Error:", result["error"]
    )

# Generate complete report
report = engine.get_performance_report()

print("\n========== PERFORMANCE REPORT ==========")

print("\nClassification Metrics:")
for name, value in report["classification"].items():
    print(f"{name}: {value:.4f}")

print("\nDrift Metrics:")
for name, value in report["drift"].items():
    print(f"{name}: {value}")

print("\nRetraining Count:", report["retraining_count"])
print("Buffer Size:", report["buffer_size"])

print("\nFull Evaluation Test Completed.")
