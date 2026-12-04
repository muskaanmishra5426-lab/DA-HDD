
import csv
from pathlib import Path
from typing import Iterator


class CSVStream:
    """Read a CSV dataset as a sequence of record batches."""

    def __init__(self, file_path: str, batch_size: int = 100):
        self.file_path = Path(file_path)
        self.batch_size = batch_size

        if self.batch_size <= 0:
            raise ValueError("batch_size must be greater than zero")

        if not self.file_path.is_file():
            raise FileNotFoundError(
                f"Dataset not found: {self.file_path}"
            )

    def read_batches(self) -> Iterator[list[dict[str, str]]]:
        """Yield CSV records in batches."""

        with self.file_path.open(
            mode="r",
            newline="",
            encoding="utf-8"
        ) as csv_file:

            reader = csv.DictReader(csv_file)

            if not reader.fieldnames:
                raise ValueError("CSV file is empty or has no header")

            if any(not name.strip() for name in reader.fieldnames):
                raise ValueError("CSV contains an empty column name")

            batch = []

            for row in reader:
                batch.append(row)

                if len(batch) == self.batch_size:
                    yield batch
                    batch = []

            if batch:
                yield batch
