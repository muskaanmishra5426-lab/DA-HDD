
from src.model import FraudDetectionModel

model = FraudDetectionModel()

# Training data
features = [
    [500.0, 1],
    [1200.0, 0],
    [8500.0, 1],
    [300.0, 0],
    [9000.0, 1],
    [700.0, 0]
]

labels = [0, 0, 1, 0, 1, 0]

# Train the model
model.train(features, labels)

print("Model Training: Successful")

# Test prediction
test_transaction = [[8500.0, 1]]

prediction = model.predict(test_transaction)

print("Predicted Fraud Status:", prediction[0])

if prediction[0] == 1:
    print("Result: Fraud")
else:
    print("Result: Not Fraud")

