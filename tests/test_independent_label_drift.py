from src.adaptive_engine import AdaptiveEngine
from src.synthetic_scenarios import SyntheticScenarioGenerator


print("Starting Independent Label Drift Test...")


generator = SyntheticScenarioGenerator(
    threshold=5000.0
)

engine = AdaptiveEngine(
    buffer_size=100,
    stable_records_to_rearm=30
)


# Phase 1: Initial Training using Concept A

training_records = generator.generate_records(
    start_index=0,
    count=120,
    concept="A"
)

training_features = [
    record[0] for record in training_records
]

training_labels = [
    record[1] for record in training_records
]

engine.initialize_model(
    training_features,
    training_labels
)

print("\nInitial Model Training Completed")


# Phase 2: Stable Concept A

print("\nPhase 1: Stable Concept A")

stable_records = generator.generate_records(
    start_index=120,
    count=100,
    concept="A"
)

stable_errors = 0

for features, actual_label in stable_records:

    result = engine.process_record(
        features,
        actual_label
    )

    stable_errors += result["error"]

print("Stable Records Processed: 100")
print("Stable Prediction Errors:", stable_errors)


# Phase 3: Introduce Concept B

print("\nPhase 2: Concept Drift - A to B")

engine.start_true_drift()

drift_records = generator.generate_records(
    start_index=220,
    count=150,
    concept="B"
)

previous_status = None
adaptation_count = 0

for features, actual_label in drift_records:

    result = engine.process_record(
        features,
        actual_label
    )

    status = result["detection"]["hybrid"]

    if status != previous_status:
        print(
            f"Instance {engine.instance_count}: {status}"
        )
        previous_status = status

    if result["adaptation"] is not None:

        print("Adaptation:", result["adaptation"])

        if result["adaptation"]["adapted"]:
            adaptation_count += 1

engine.end_true_drift()


# Phase 4: Independent Post-Adaptation Evaluation

print("\nPhase 3: Post-Adaptation Evaluation")

evaluation_records = generator.generate_records(
    start_index=370,
    count=100,
    concept="B"
)

post_adaptation_errors = 0

for features, actual_label in evaluation_records:

    result = engine.process_record(
        features,
        actual_label
    )

    post_adaptation_errors += result["error"]

correct_predictions = (
    len(evaluation_records) - post_adaptation_errors
)

post_adaptation_accuracy = (
    correct_predictions / len(evaluation_records)
)

print("Evaluation Records:", len(evaluation_records))
print("Post-Adaptation Errors:", post_adaptation_errors)

print(
    "Post-Adaptation Accuracy:",
    f"{post_adaptation_accuracy:.4f}"
)


# Phase 5: Final Performance Report

report = engine.get_performance_report()

print("\n========== INDEPENDENT LABEL DRIFT REPORT ==========")

print("\nClassification Metrics:")

for name, value in report["classification"].items():
    print(f"{name}: {value:.4f}")

print("\nDrift Detection Metrics:")

for name, value in report["drift"].items():
    print(f"{name}: {value}")

print("\nRetraining Count:", report["retraining_count"])

print("\nSuccessful Adaptations:", adaptation_count)

print("\nIndependent Label Drift Test Completed.")