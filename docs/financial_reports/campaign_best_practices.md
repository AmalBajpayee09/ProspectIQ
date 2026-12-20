# Campaign analysis: educational checklist

- Define the business outcome and what information is available before contact.
- Use a validation split to choose a decision threshold and an untouched test set to report metrics.
- Examine precision and recall together; accuracy alone can be misleading for rare events.
- Rank a batch only after validating input quality and preserve a mapping to original rows.
- Treat SHAP explanations as model attributions and what-if comparisons as sensitivity estimates, not causal evidence.
- Validate prospect eligibility and permissions outside the model, and independently evaluate results before any deployment.
