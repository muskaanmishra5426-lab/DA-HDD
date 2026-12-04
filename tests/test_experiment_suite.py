from src.adaptive_engine import AdaptiveEngine
from src.experiment_report import ExperimentReport


REPORT_PATH = "outputs/experiment_suite_results.csv"


def create_engine():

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

    return engine


def process_record(engine, force_error):

    record = [
        500.0 + engine.instance_count,
        engine.instance_count % 2
    ]

    prediction = int(
        engine.adaptation.model.predict([record])[0]
    )

    actual_label = (
        1 - prediction if force_error
        else prediction
    )

    return engine.process_record(
        record,
        actual_label
    )


def run_controlled_phase(engine, phase_name, count, force_errors):

    print(f"\n{phase_name}")

    previous_status = None

    for _ in range(count):

        result = process_record(
            engine,
            force_errors
        )

        status = result["detection"]["hybrid"]

        if status != previous_status:
            print(
                f"Instance {engine.instance_count}: {status}"
            )
            previous_status = status

        if result["adaptation"] is not None:
            print("Adaptation:", result["adaptation"])

    print("Phase Completed")


def save_experiment(experiment_name, engine, reporter):

    report = engine.get_performance_report()

    print(f"\n========== {experiment_name} REPORT ==========")

    for name, value in report["drift"].items():
        print(f"{name}: {value}")

    print("Retraining Count:", report["retraining_count"])

    saved_file = reporter.save_result(
        experiment_name=experiment_name,
        report=report,
        file_path=REPORT_PATH
    )

    print("Saved:", saved_file)


def run_sudden_drift(reporter):

    print("\n\n######## SUDDEN DRIFT EXPERIMENT ########")

    engine = create_engine()

    run_controlled_phase(
        engine,
        "Stable Concept",
        100,
        False
    )

    engine.start_true_drift()

    run_controlled_phase(
        engine,
        "Sudden Drift",
        100,
        True
    )

    engine.end_true_drift()

    save_experiment(
        "Sudden Drift",
        engine,
        reporter
    )


def run_gradual_drift(reporter):

    print("\n\n######## GRADUAL DRIFT EXPERIMENT ########")

    engine = create_engine()

    run_controlled_phase(
        engine,
        "Stable Concept",
        100,
        False
    )

    engine.start_true_drift()

    print("\nGradual Drift Transition")

    error_accumulator = 0.0
    previous_status = None

    for i in range(200):

        error_rate = (i + 1) / 200
        error_accumulator += error_rate

        force_error = error_accumulator >= 1.0

        if force_error:
            error_accumulator -= 1.0

        result = process_record(
            engine,
            force_error
        )

        status = result["detection"]["hybrid"]

        if status != previous_status:
            print(
                f"Instance {engine.instance_count}: {status}"
            )
            previous_status = status

        if result["adaptation"] is not None:
            print("Adaptation:", result["adaptation"])

    engine.end_true_drift()

    print("Gradual Drift Phase Completed")

    save_experiment(
        "Gradual Drift",
        engine,
        reporter
    )


def run_recurring_drift(reporter):

    print("\n\n######## RECURRING DRIFT EXPERIMENT ########")

    engine = create_engine()

    run_controlled_phase(
        engine,
        "Initial Stable Concept",
        100,
        False
    )

    engine.start_true_drift()

    run_controlled_phase(
        engine,
        "First Drift",
        100,
        True
    )

    engine.end_true_drift()

    run_controlled_phase(
        engine,
        "Recovery",
        100,
        False
    )

    engine.start_true_drift()

    run_controlled_phase(
        engine,
        "Recurring Drift",
        100,
        True
    )

    engine.end_true_drift()

    save_experiment(
        "Recurring Drift",
        engine,
        reporter
    )


def main():

    reporter = ExperimentReport()

    run_sudden_drift(reporter)

    run_gradual_drift(reporter)

    run_recurring_drift(reporter)

    print("\n===================================")
    print("ALL EXPERIMENTS COMPLETED")
    print("===================================")

    print("Final CSV Report:", REPORT_PATH)


if __name__ == "__main__":
    main()