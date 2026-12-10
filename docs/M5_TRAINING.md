# Bachi M5 — Training primitives

M5 adds deterministic CPU float32 training operations without external ML libraries or pretrained weights.

## Components
- Stable mean softmax cross-entropy and mean-squared-error losses.
- Backpropagation for a fully connected layer.
- Embedding lookup and repeated-index gradient accumulation.
- AdamW with bias correction and decoupled weight decay.

## Loss conventions
softmax_cross_entropy expects logits [batch, classes] and one integer class label per row. It returns the mean loss and the gradient divided by batch size. mean_squared_error averages over all elements and returns the prediction gradient.

## Gradient conventions
linear_backward uses weights [out_features, in_features] and returns gradients for input, weights, and bias. embedding_lookup accepts token IDs and returns [sequence, width]. embedding_backward sums contributions when an ID occurs more than once.

## Scope
These are validated building blocks for training randomly initialized parameters. They do not yet constitute a fully trainable transformer: every model layer needs a backward implementation, and a production trainer still needs batching, checkpoint/resume, evaluation, and model-specific gradient flow. Do not describe M5 as a trained ChatGPT-equivalent model. The code has no network access or third-party runtime dependency.
