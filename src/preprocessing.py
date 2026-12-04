class DataPreprocessor:
    """Clean and convert incoming transaction records."""

    def preprocess(self, record: dict) -> dict:

        processed_record = {
            "transaction_id": int(record["transaction_id"]),
            "amount": float(record["amount"]),
            "transaction_type": record["transaction_type"].strip().lower(),
            "is_fraud": int(record["is_fraud"])
        }

        if processed_record["amount"] < 0:
            raise ValueError("Transaction amount cannot be negative")

        if processed_record["is_fraud"] not in (0, 1):
            raise ValueError("is_fraud must be either 0 or 1")

        return processed_record