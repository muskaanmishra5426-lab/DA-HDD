
import csv
from pathlib import Path


class ExperimentComparison:
    """Compare multiple synthetic drift experiments."""

    def __init__(
        self,
        input_files=None,
        output_file="outputs/experiment_comparison.txt"
    ):

        self.input_files = input_files or [
            "outputs/experiment_suite_results.csv",
            "outputs/experiment_results.csv"
        ]

        self.output_file = Path(output_file)

    def read_experiments(self):

        experiments = {}

        required_columns = [
            "experiment",
            "detected_drifts",
            "false_alarms",
            "missed_drifts",
            "drift_precision",
            "drift_recall",
            "average_detection_delay",
            "retraining_count"
        ]

        for file_name in self.input_files:

            input_path = Path(file_name)

            if not input_path.is_file():
                continue

            with input_path.open(
                mode="r",
                newline="",
                encoding="utf-8"
            ) as csv_file:

                reader = csv.DictReader(csv_file)

                fields = reader.fieldnames or []

                missing = [
                    column
                    for column in required_columns
                    if column not in fields
                ]

                if missing:
                    raise ValueError(
                        f"Missing columns in {file_name}: {missing}"
                    )

                for row in reader:

                    name = row.get("experiment")

                    if not name:
                        continue

                    existing = experiments.get(name)

                    # Prefer the record containing more complete data
                    if existing is None:
                        experiments[name] = row

                    else:

                        old_count = sum(
                            value not in (None, "")
                            for value in existing.values()
                        )

                        new_count = sum(
                            value not in (None, "")
                            for value in row.values()
                        )

                        if new_count > old_count:
                            experiments[name] = row

        if not experiments:
            raise ValueError(
                "No experiment results found in the input CSV files"
            )

        return list(experiments.values())

    @staticmethod
    def number(row, key):

        value = row.get(key)

        if value in (None, ""):
            return None

        return float(value)

    def generate_report(self):

        rows = self.read_experiments()

        total_detected = sum(
            int(self.number(row, "detected_drifts"))
            for row in rows
        )

        total_false_alarms = sum(
            int(self.number(row, "false_alarms"))
            for row in rows
        )

        total_missed = sum(
            int(self.number(row, "missed_drifts"))
            for row in rows
        )

        total_retraining = sum(
            int(self.number(row, "retraining_count"))
            for row in rows
        )

        overall_precision = (
            total_detected / (total_detected + total_false_alarms)
            if total_detected + total_false_alarms else 0
        )

        overall_recall = (
            total_detected / (total_detected + total_missed)
            if total_detected + total_missed else 0
        )

        weighted_delay_sum = sum(
            (self.number(row, "average_detection_delay") or 0)
            * int(self.number(row, "detected_drifts"))
            for row in rows
        )

        overall_delay = (
            weighted_delay_sum / total_detected
            if total_detected else 0
        )

        # Warning metrics are aggregated only from experiments
        # where warning tracking was actually recorded.

        warning_rows = [
            row for row in rows
            if row.get("total_warning_episodes") not in (None, "")
        ]

        total_true_warnings = sum(
            int(self.number(row, "true_warning_episodes"))
            for row in warning_rows
        )

        total_false_warnings = sum(
            int(self.number(row, "false_warning_episodes"))
            for row in warning_rows
        )

        total_warnings = sum(
            int(self.number(row, "total_warning_episodes"))
            for row in warning_rows
        )

        detected_rows = [
            row for row in rows
            if int(self.number(row, "detected_drifts")) > 0
        ]

        fastest = min(
            detected_rows,
            key=lambda row: self.number(
                row, "average_detection_delay"
            )
        ) if detected_rows else None

        slowest = max(
            detected_rows,
            key=lambda row: self.number(
                row, "average_detection_delay"
            )
        ) if detected_rows else None

        lines = [
            "========== DA-HDD CONSOLIDATED EXPERIMENT REPORT ==========",
            "",
            f"Total Experiment Scenarios: {len(rows)}",
            "",
            "========== EXPERIMENT-WISE RESULTS ==========",
            ""
        ]

        for row in rows:

            lines.extend([
                f"Experiment: {row['experiment']}",
                f"Detected Drifts: {row['detected_drifts']}",
                f"False Alarms: {row['false_alarms']}",
                f"Missed Drifts: {row['missed_drifts']}",
                f"Drift Precision: {float(row['drift_precision']):.4f}",
                f"Drift Recall: {float(row['drift_recall']):.4f}",
                (
                    "Average Detection Delay: "
                    f"{float(row['average_detection_delay']):.2f}"
                ),
                f"Retraining Count: {row['retraining_count']}"
            ])

            if row.get("total_warning_episodes") not in (None, ""):

                lines.extend([
                    f"True Warning Episodes: {row['true_warning_episodes']}",
                    f"False Warning Episodes: {row['false_warning_episodes']}",
                    f"Total Warning Episodes: {row['total_warning_episodes']}"
                ])

            else:
                lines.append(
                    "Warning Tracking: Not recorded in this experiment"
                )

            lines.append("")

        lines.extend([
            "========== OVERALL DRIFT RESULTS ==========",
            f"Total Detected Drifts: {total_detected}",
            f"Total False Alarms: {total_false_alarms}",
            f"Total Missed Drifts: {total_missed}",
            f"Overall Drift Precision: {overall_precision:.4f}",
            f"Overall Drift Recall: {overall_recall:.4f}",
            f"Weighted Average Detection Delay: {overall_delay:.2f}",
            f"Total Retraining Count: {total_retraining}",
            "",
            "========== WARNING ANALYSIS ==========",
            f"Experiments With Warning Tracking: {len(warning_rows)}",
            f"Observed True Warning Episodes: {total_true_warnings}",
            f"Observed False Warning Episodes: {total_false_warnings}",
            f"Observed Total Warning Episodes: {total_warnings}",
            ""
        ])

        if fastest:
            lines.append(
                "Fastest Detection Scenario: "
                f"{fastest['experiment']} "
                f"({float(fastest['average_detection_delay']):.2f} records)"
            )

        if slowest:
            lines.append(
                "Slowest Detection Scenario: "
                f"{slowest['experiment']} "
                f"({float(slowest['average_detection_delay']):.2f} records)"
            )

        lines.extend([
            "",
            "Note:",
            "Results are from controlled synthetic experiments.",
            "Warning metrics are available only for experiments",
            "where warning tracking was enabled.",
            "These results do not establish real-world performance.",
            ""
        ])

        report_text = "\n".join(lines)

        self.output_file.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self.output_file.write_text(
            report_text,
            encoding="utf-8"
        )

        print(report_text)

        print(
            "\nComparison Report Saved:",
            self.output_file
        )

        return report_text
