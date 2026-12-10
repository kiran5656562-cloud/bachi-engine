# Bachi corpus preparation

Bachi must learn from real, useful text—not repeated templates, random bytes, or
empty padding. A large checkpoint trained on a tiny corpus is still a poor model.

## 1. Prepare a source and its metadata

Keep the source text and a metadata JSON file together. The metadata records the
source identity and the licence/attribution information supplied by the dataset
publisher or the person who created the text.

Example `corpus-metadata.json`:

```json
{
  "title": "Dataset title",
  "source": "Publisher name and canonical source URL",
  "license": "Exact licence name and version",
  "attribution": "Required attribution text"
}
```

Do not use text unless its licence permits the intended use. The audit tool records
these declarations; it cannot verify ownership, licence terms, or factual quality.
Exclude private conversations, personal data, unsafe material, and content you do
not have permission to use.

## 2. Audit and create a deterministic holdout

Run from the repository root:

```sh
python3 tools/audit_corpus.py corpus.txt \
  --metadata corpus-metadata.json \
  --out-dir build/corpus
```

The tool:
- requires valid UTF-8 and at least ten non-empty paragraphs;
- detects exact duplicate paragraphs and stops if more than 5% are duplicates;
- creates a reproducible paragraph-level 90/10 train/validation split;
- writes SHA-256 provenance, approximate word counts, source metadata, and split
  counts to `manifest.json`.

The split is deterministic for a given source. Do not train on
`validation.txt`; keep it untouched for future evaluation. The word counts are
rough corpus statistics, not a measure of language quality.

## 3. Train with held-out validation

Build `bachi_rnn_train` and pass both the training and validation files:

```sh
bachi_rnn_train build/corpus/train.txt tokenizer.bpe model.brnn 512 32 3 build/corpus/validation.txt
```

The optional final argument enables held-out next-token cross-entropy reporting
before training and after every epoch. The tokenizer is trained only on the
training split; validation text is encoded for evaluation and never used for
gradient updates. Compare train and validation loss. Falling training loss
alongside rising validation loss is a warning for overfitting. Keep the
validation file and manifest with every experiment.

## Current limitations

This is a corpus hygiene and provenance step, not a dataset download or a claim
that a large corpus has been collected. It does not automatically fetch external
datasets, establish their licences, assess factual correctness, or evaluate model
quality. The current RNN remains a small experimental architecture; a useful
conversational model still needs a much larger legally usable corpus, a proper
held-out evaluation loop, and substantial training compute.
