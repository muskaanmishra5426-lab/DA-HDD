
from src.feedback import PredictionFeedback

feedback = PredictionFeedback()

# Case 1: Correct prediction
result1 = feedback.evaluate(
    prediction=1,
    actual_label=1
)

print("Case 1:", result1)

# Case 2: Incorrect prediction
result2 = feedback.evaluate(
    prediction=1,
    actual_label=0
)

print("Case 2:", result2)
