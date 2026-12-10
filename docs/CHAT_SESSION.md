# Conversation session API

The bachi::chat::ChatSession API adds bounded multi-turn conversation state around the current inference runtime. It stores user/assistant turns, adds a system instruction, builds a role-labelled transcript, and commits a turn only when generation succeeds. History can be reset; the system instruction can be replaced.

## Important capability boundary

The current inference model is TinyBigramModel. It predicts the next token from only the most recent token. Although ChatSession supplies a transcript containing earlier turns, the current model cannot attend to that context or understand role labels. Therefore this is conversation-state plumbing, not yet a genuine conversational AI. It will not reliably answer questions, follow instructions, or remember previous turns semantically.

A genuine local conversational model still requires:
1. A trainable full-context architecture (the M4 hybrid mixer needs learned projections and complete gradient/backprop support).
2. A dialogue-formatted training corpus with appropriate rights and quality.
3. Training and evaluation on suitable compute, followed by a compact checkpoint.
4. Inference support for that checkpoint and integration into the Android app.

No pretrained model or online service is used by this session layer.
