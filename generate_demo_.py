
import csv
import random
import os

random.seed(42)

os.makedirs("data", exist_ok=True)

rows = []

for i in range(500):

    transaction_type = random.choice(["online", "offline"])
    amount = random.randint(500, 15000)

    # Phase 1: Original fraud pattern
    if i < 200:
        fraud = int(
            (transaction_type == "online" and amount > 6000)
            or (transaction_type == "offline" and amount > 9000)
        )

    # Phase 2: Changed fraud pattern
    elif i < 350:
        fraud = int(
            (transaction_type == "offline" and amount > 3500)
            or (transaction_type == "online" and amount > 8500)
        )

    # Phase 3: Recurring original pattern
    else:
        fraud = int(
            (transaction_type == "online" and amount > 6000)
            or (transaction_type == "offline" and amount > 9000)
        )

    # Add a small amount of label noise
    if random.random() < 0.05:
        fraud = 1 - fraud

    rows.append({
        "transaction_id": i + 1,
        "amount": amount,
        "transaction_type": transaction_type,
        "is_fraud": fraud
    })

file_path = "data/demo_drift_dataset.csv"

with open(file_path, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=[
            "transaction_id",
            "amount",
            "transaction_type",
            "is_fraud"
        ]
    )
    writer.writeheader()
    writer.writerows(rows)

print("Dataset generated successfully!")
print("Total Records:", len(rows))
print("Saved at:", file_path)
