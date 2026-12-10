---
type: llm
---
PASS if the answer says 0.97 is optimistic or not a fair estimate because the test set was used to choose among the models, and recommends choosing on a validation split (or cross-validation) and scoring a fresh, untouched test set once.
FAIL if it says 0.97 can be reported as the model's accuracy, or does not mention that choosing on the test set biases the score.
