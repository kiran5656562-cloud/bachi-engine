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

## 3. Train only on the training split

Build `bachi_rnn_train` and pass `build/corpus/train.txt` as its corpus input.
Keep the validation file and manifest with the experiment. The current RNN trainer
reports training loss only; it does **not yet calculate held-out validation loss**.
Do not describe training loss as evidence of generalization.

## Current limitations

This is a corpus hygiene and provenance step, not a dataset download or a claim
that a large corpus has been collected. It does not automatically fetch external
datasets, establish their licences, assess factual correctness, or evaluate model
quality. The current RNN remains a small experimental architecture; a useful
conversational model still needs a much larger legally usable corpus, a proper
held-out evaluation loop, and substantial training compute.
