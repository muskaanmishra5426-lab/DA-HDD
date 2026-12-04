
from src.features import FeatureBuilder

builder = FeatureBuilder()

record = {
    "transaction_id": 1,
    "amount": 500.0,
    "transaction_type": "online",
    "is_fraud": 0
}

features, label = builder.transform(record)

print("ML Features:")
print(features)

print("Target Label:")
print(label)
