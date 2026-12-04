
from src.ddm import DDM

detector = DDM(min_instances=30)

print("Starting DDM Test...\n")

# Phase 1: Mostly correct predictions
for i in range(100):
    status = detector.update(0)

print("Phase 1 - Normal Data:", status)

# Phase 2: Increasing prediction errors
for i in range(100):
    status = detector.update(1)

    if status != "stable":
        print(f"Detection at instance {i + 101}: {status}")
        break
print("\nDDM Test Completed.")
