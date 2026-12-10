# M5.1 — AdamW Optimizer

Adds an AdamW optimizer for a single tensor parameter.

- Maintains first and second moments.
- Applies bias correction and decoupled weight decay.
- Validates hyperparameters and gradient shape.
- Parameter, moments, and step count update transactionally only after all values validate.
- This is an optimizer primitive only. Backpropagation, loss functions, batching, checkpointing, and a full training loop are not yet implemented.
