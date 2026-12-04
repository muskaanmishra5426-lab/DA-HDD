
from src.model import FraudDetectionModel

model = FraudDetectionModel()

# Train the model
features = [
    [500.0, 1],
    [8500.0, 0],
    [1200.0, 1],
    [9000.0, 0]
]

labels = [0, 1, 0, 1]

model.train(features, labels)

print("Before Reset:")
print("Model Trained:", model.is_trained)

# Reset the model
model.reset()

print("\nAfter Reset:")
print("Model Trained:", model.is_trained)

# Verify prediction is blocked after reset
try:
    model.predict([[500.0, 1]])
except RuntimeError as error:
    print("Prediction Check:", error)
