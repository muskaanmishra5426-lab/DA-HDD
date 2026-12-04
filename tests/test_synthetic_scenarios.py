from src.synthetic_scenarios import SyntheticScenarioGenerator


print("Starting Synthetic Scenario Generator Test...")

generator = SyntheticScenarioGenerator(
    threshold=5000.0
)


# Generate records under Concept A
concept_a = generator.generate_records(
    start_index=0,
    count=6,
    concept="A"
)

# Generate records under Concept B
concept_b = generator.generate_records(
    start_index=0,
    count=6,
    concept="B"
)


print("\nConcept A Results:")

for features, label in concept_a:
    print(f"Features: {features} | Actual Label: {label}")


print("\nConcept B Results:")

for features, label in concept_b:
    print(f"Features: {features} | Actual Label: {label}")


# Verify the generated data
for record_a, record_b in zip(concept_a, concept_b):

    features_a, label_a = record_a
    features_b, label_b = record_b

    assert features_a == features_b
    assert label_a == 1 - label_b


print("\nVerification Passed!")
print("Features remain the same across concepts.")
print("Labels change according to concept rules.")

print("\nSynthetic Scenario Generator Test Completed.")