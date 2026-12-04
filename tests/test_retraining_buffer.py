
from src.retraining_buffer import RetrainingBuffer

buffer = RetrainingBuffer(max_size=3)

# Add training records
buffer.add([500.0, 1], 0)
buffer.add([1200.0, 0], 0)
buffer.add([8500.0, 1], 1)

print("Buffer Size:", buffer.size())

# Add one more record
buffer.add([9000.0, 1], 1)

print("Buffer Size After New Record:", buffer.size())

features, labels = buffer.get_data()

print("Features:", features)
print("Labels:", labels)
