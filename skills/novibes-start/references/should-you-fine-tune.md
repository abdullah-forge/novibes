# Should you train or fine-tune at all?

Pick the first row that fits, and put the reason in the brief's `why_ml` field.

| Your situation | Do this | Track |
|---|---|---|
| A table with a label column (churn, fraud, price, demand) | Gradient-boosted trees after a dumb baseline. An LLM is the wrong tool. | tabular |
| A fixed rule or threshold already does the job | Ship the rule, and measure it like a model. | none |
| The model lacks facts that change (docs, prices, policies) | Use retrieval (RAG). Fine-tuning does not keep facts current. | none |
| Fewer than about 50 good examples of the behaviour you want | Prompt with those examples first. | none |
| Hundreds to thousands of good examples of a format, style or narrow task | LoRA/QLoRA supervised fine-tuning of a small open model | llm |
| A large API model works, but cost or latency is too high on a narrow task | Distil: fine-tune a small model on the large model's checked outputs. Check the provider's terms first. | llm |
| You only have preferences ("A is better than B") | DPO, which is not in v1 | later |
| No NVIDIA GPU or Apple Silicon | Use a free Colab or Kaggle T4, or don't fine-tune | llm (remote) |

The numbers are rough rules of thumb, not thresholds. Either way, measure against the dumb baseline.
