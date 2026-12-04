
from src.adwin import ADWINDetector

detector = ADWINDetector(
    delta=0.002,
    min_window=20
)

print("Starting ADWIN Prototype Test...\n")

# Phase 1: Normal data (no prediction errors)
for i in range(200):
    status = detector.update(0)

print("Phase 1 - Normal Data:", status)

# Phase 2: Sudden increase in prediction errors
for i in range(200):
    status = detector.update(1)

    if status == "drift":
        print(f"Drift detected at instance {i + 201}")
        break

print("\nADWIN Prototype Test Completed.")
