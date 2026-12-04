from src.adaptive_engine import AdaptiveEngine
from src.experiment_report import ExperimentReport


engine = AdaptiveEngine(
    buffer_size=100,
    stable_records_to_rearm=30
)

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

print("Initial Training Completed")


def run_phase(name, make_errors, mark_drift=False):

    print(f"\n{name}")

    if mark_drift:
        engine.start_true_drift()

    previous_status = None

    for i in range(100):

        record = [500.0 + i, i % 2]

        prediction = int(
            engine.adaptation.model.predict([record])[0]
        )

        actual_label = (
            1 - prediction if make_errors
            else prediction
        )

        result = engine.process_record(
            record,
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

    if mark_drift:
        engine.end_true_drift()

    print("Phase Completed")


run_phase("Phase 1: Stable Concept", False)
run_phase("Phase 2: First Drift", True, True)
run_phase("Phase 3: Recovery", False)
run_phase("Phase 4: Recurring Drift", True, True)


report = engine.get_performance_report()

print("\n========== UPDATED RECURRING DRIFT REPORT ==========")

for name, value in report["drift"].items():
    print(f"{name}: {value}")

print("\nRetraining Count:", report["retraining_count"])
print("Buffer Size:", report["buffer_size"])


reporter = ExperimentReport()

saved_file = reporter.save_result(
    experiment_name="Recurring Drift",
    report=report
)

print("\nExperiment Report Saved:", saved_file)

print("\nLifecycle Management Test Completed")