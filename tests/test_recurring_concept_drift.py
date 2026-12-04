from src.adaptive_engine import AdaptiveEngine
from src.synthetic_scenarios import SyntheticScenarioGenerator
from src.experiment_report import ExperimentReport


print("Starting Recurring Concept Drift Test...")


generator = SyntheticScenarioGenerator(
    threshold=5000.0
)

engine = AdaptiveEngine(
    buffer_size=100,
    stable_records_to_rearm=30
)


# Initial Training: Concept A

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


def run_phase(name, start_index, count, concept, mark_drift=False):

    print(f"\n{name}")

    if mark_drift:
        engine.start_true_drift()

    records = generator.generate_records(
        start_index=start_index,
        count=count,
        concept=concept
    )

    errors = 0
    previous_status = None

    for features, actual_label in records:

        result = engine.process_record(
            features,
            actual_label
        )

        errors += result["error"]

        status = result["detection"]["hybrid"]

        if status != previous_status:

            print(
                f"Instance {engine.instance_count}: {status}"
            )

            previous_status = status

        if result["adaptation"] is not None:
            print("Adaptation:", result["adaptation"])

    if mark_drift:
        engine.end_true_drift()

    accuracy = (count - errors) / count

    print("Records Processed:", count)
    print("Prediction Errors:", errors)
    print("Phase Accuracy:", f"{accuracy:.4f}")

    return accuracy


# Phase 1: Stable Concept A

run_phase(
    "Phase 1: Stable Concept A",
    120,
    100,
    "A"
)


# Phase 2: First Drift A -> B

run_phase(
    "Phase 2: First Drift A to B",
    220,
    150,
    "B",
    mark_drift=True
)


# Phase 3: Recovery under Concept B

run_phase(
    "Phase 3: Recovery under Concept B",
    370,
    200,
    "B"
)

print(
    "\nDetector Armed Before Recurring Drift:",
    engine.detector_armed
)


# Phase 4: Recurring Drift B -> A

run_phase(
    "Phase 4: Recurring Drift B to A",
    570,
    150,
    "A",
    mark_drift=True
)


# Phase 5: Post-Adaptation Evaluation

run_phase(
    "Phase 5: Post-Adaptation Concept A Evaluation",
    720,
    100,
    "A"
)


# Generate Performance Report

report = engine.get_performance_report()

print("\n========== RECURRING CONCEPT DRIFT REPORT ==========")

print("\nClassification Metrics:")

for name, value in report["classification"].items():
    print(f"{name}: {value:.4f}")

print("\nDrift Detection Metrics:")

for name, value in report["drift"].items():
    print(f"{name}: {value}")

print("\nRetraining Count:", report["retraining_count"])


# Save experiment results to CSV

reporter = ExperimentReport()

saved_file = reporter.save_result(
    experiment_name="Recurring Concept Drift",
    report=report
)

print("\nExperiment Report Saved:", saved_file)

print("\nRecurring Concept Drift Test Completed.")