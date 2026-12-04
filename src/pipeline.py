
from src.data_stream import CSVStream
from src.preprocessing import DataPreprocessor


class DataPipeline:
    """Connect CSV streaming with data preprocessing."""

    def __init__(self, file_path: str, batch_size: int = 3):
        self.stream = CSVStream(
            file_path=file_path,
            batch_size=batch_size
        )

        self.preprocessor = DataPreprocessor()

    def process_batches(self):
        """Read batches and preprocess every record."""

        for batch in self.stream.read_batches():
            processed_batch = []

            for record in batch:
                processed_record = self.preprocessor.preprocess(record)
                processed_batch.append(processed_record)

            yield processed_batch
