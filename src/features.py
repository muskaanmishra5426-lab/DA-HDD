
class FeatureBuilder:
    """Convert processed records into ML features and labels."""

    def transform(self, record: dict):
        features = {
            "amount": float(record["amount"]),
            "transaction_type": (
                1 if record["transaction_type"] == "online" else 0
            )
        }

        label = int(record["is_fraud"])

        return features, label
