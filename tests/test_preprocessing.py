from src.preprocessing import DataPreprocessor

preprocessor = DataPreprocessor()

raw_record = {
    "transaction_id": "1",
    "amount": "500",
    "transaction_type": "ONLINE",
    "is_fraud": "0"
}

result = preprocessor.preprocess(raw_record)

print("Processed Record:")
print(result)

print("Amount Data Type:", type(result["amount"]))
print("Fraud Data Type:", type(result["is_fraud"]))