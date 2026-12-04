
from src.adaptation import ModelAdaptationController

controller = ModelAdaptationController(buffer_size=5)

# Add recent labeled records
controller.add_record([500.0, 1], 0)
controller.add_record([8500.0, 1], 1)
controller.add_record([1200.0, 0], 0)
controller.add_record([9000.0, 1], 1)

print("Buffer Size:", controller.buffer.size())

# Trigger adaptation
result = controller.adapt()

print("Adaptation Result:", result)
print("Model Trained:", controller.model.is_trained)
print("Retraining Count:", controller.retraining_count)
