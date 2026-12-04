import random


class SyntheticScenarioGenerator:
    """Generate diverse labeled data using independent concept rules."""

    def __init__(self, threshold=5000.0):

        if threshold <= 0:
            raise ValueError("Threshold must be positive")

        self.threshold = threshold

    def generate_record(self, index, concept="A"):

        if index < 0:
            raise ValueError("Index cannot be negative")

        concept = concept.upper()

        if concept not in ("A", "B"):
            raise ValueError("Concept must be A or B")

        # Generate reproducible but diverse features
        rng = random.Random(index)

        amount = round(
            rng.uniform(100.0, 10000.0),
            2
        )

        transaction_type = rng.randint(0, 1)

        features = [
            amount,
            transaction_type
        ]

        # Concept A: High amount means fraud
        label = int(amount >= self.threshold)

        # Concept B: Reverse the relationship
        if concept == "B":
            label = 1 - label

        return features, label

    def generate_records(self, start_index, count, concept="A"):

        if start_index < 0:
            raise ValueError("Start index cannot be negative")

        if count < 0:
            raise ValueError("Count cannot be negative")

        return [
            self.generate_record(i, concept)
            for i in range(start_index, start_index + count)
        ]