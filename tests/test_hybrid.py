
from src.hybrid_detector import HybridDriftDetector

detector = HybridDriftDetector()

print("Starting Hybrid Drift Detection Test...\n")

# Phase 1: Normal data
print("Phase 1: Normal Data")

for i in range(200):
    result = detector.update(0)

print("DDM:", result["ddm"])
print("ADWIN:", result["adwin"])
print("HYBRID:", result["hybrid"])

# Phase 2: Sudden increase in errors
print("\nPhase 2: Increasing Prediction Errors")

for i in range(200):
    result = detector.update(1)

    if result["hybrid"] != "stable":
        print(f"Instance {i + 201}: {result}")
        
    if result["hybrid"] == "confirmed_drift":
        print("\nConfirmed Drift Detected!")
        break

print("\nHybrid Test Completed.")
