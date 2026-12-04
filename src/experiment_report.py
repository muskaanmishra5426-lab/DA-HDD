import csv
from pathlib import Path


class ExperimentReport:
    """Save experiment evaluation results into CSV."""

    def save_result(
        self,
        experiment_name,
        report,
        file_path="outputs/experiment_results.csv"
    ):

        output_path = Path(file_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        classification = report["classification"]
        drift = report["drift"]

        row = {
            "experiment": experiment_name,
            "accuracy": classification["accuracy"],
            "classification_precision": classification["precision"],
            "classification_recall": classification["recall"],
            "f1_score": classification["f1_score"],
            "false_positive_rate": classification["false_positive_rate"],
            "detected_drifts": drift["detected_drifts"],
            "false_alarms": drift["false_alarms"],
            "missed_drifts": drift["missed_drifts"],
            "drift_precision": drift["drift_precision"],
            "drift_recall": drift["drift_recall"],
            "average_detection_delay": drift["average_detection_delay"],
            "true_warning_episodes": drift.get(
                "true_warning_episodes", 0
            ),
            "false_warning_episodes": drift.get(
                "false_warning_episodes", 0
            ),
            "total_warning_episodes": drift.get(
                "total_warning_episodes", 0
            ),
            "retraining_count": report["retraining_count"]
        }

        existing_rows = []
        existing_fields = []

        file_has_data = (
            output_path.exists()
            and output_path.stat().st_size > 0
        )

        if file_has_data:

            with output_path.open(
                mode="r",
                newline="",
                encoding="utf-8"
            ) as csv_file:

                reader = csv.DictReader(csv_file)

                existing_fields = reader.fieldnames or []
                existing_rows = list(reader)

        # Preserve old columns and add any new columns
        fieldnames = existing_fields + [
            field for field in row
            if field not in existing_fields
        ]

        if not fieldnames:
            fieldnames = list(row.keys())

        # Migrate an older CSV header safely
        if file_has_data and fieldnames != existing_fields:

            with output_path.open(
                mode="w",
                newline="",
                encoding="utf-8"
            ) as csv_file:

                writer = csv.DictWriter(
                    csv_file,
                    fieldnames=fieldnames
                )

                writer.writeheader()
                writer.writerows(existing_rows)

        # Append the new experiment result
        with output_path.open(
            mode="a",
            newline="",
            encoding="utf-8"
        ) as csv_file:

            writer = csv.DictWriter(
                csv_file,
                fieldnames=fieldnames
            )

            if not file_has_data:
                writer.writeheader()

            writer.writerow(row)

        return str(output_path)