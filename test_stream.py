
from src.data_stream import CSVStream

stream = CSVStream(
    file_path="data/sample_data.csv",
    batch_size=3
)

for batch_number, batch in enumerate(
    stream.read_batches(),
    start=1
):
    print(f"\nBatch {batch_number}")
    print(batch)
