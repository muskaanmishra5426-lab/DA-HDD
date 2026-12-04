
from src.pipeline import DataPipeline

pipeline = DataPipeline(
    file_path="data/sample_data.csv",
    batch_size=3
)

for batch_number, batch in enumerate(
    pipeline.process_batches(),
    start=1
):
    print(f"\nProcessed Batch {batch_number}")

    for record in batch:
        print(record)
