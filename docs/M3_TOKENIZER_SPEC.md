# Bachi AI — M3 Tokenizer Design Specification

Status: **M3.3 implementation committed — byte fallback, UTF-8 validation, deterministic BPE training, encode/decode, and versioned checksummed vocabulary save/load added. CI verification pending. M2 device acceptance confirmed by user on 2026-12-11.**

This document defines the first tokenizer for Bachi AI. M3.1–M3.3 add tokenizer code, tests, and a versioned `.bpe` vocabulary format; they do not add model weights or an inference implementation.

## 1. Decision

Use **byte-level Byte Pair Encoding (BPE)** with all 256 possible byte values reserved as fallback tokens.

Reasons:
- Every possible byte sequence can be represented; there is no unknown-token case.
- UTF-8 text from English, Hindi, Bengali, emoji, and other scripts is preserved without requiring script-specific code.
- BPE can learn frequent byte sequences from Bachi's own permitted training corpus.
- The tokenizer and vocabulary can be trained from scratch and remain independent of third-party tokenizers.

BPE operates on UTF-8 bytes, not Unicode characters. A merge may end inside a multi-byte UTF-8 code point; this is valid internally because decoding concatenates bytes and then validates UTF-8 at the text boundary.

## 2. Initial limits (targets, not benchmark results)

- Initial vocabulary target: 8,192 token IDs.
- Byte fallback tokens: IDs 0–255, exactly one for each byte value.
- Special tokens: a small reserved range immediately after the byte tokens.
- Learned BPE tokens: remaining IDs, assigned deterministically in merge order.
- Maximum input length and maximum encoded output length must be caller-controlled; no unbounded allocation.
- The vocabulary target is configurable at training time and must be recorded in the vocabulary file.

Do not increase vocabulary size until tokenizer memory, model embedding memory, and device performance have been measured on the target phone.

## 3. Initial special-token registry

Reserve stable IDs for:
- BACHI_UNK — defensive compatibility marker; normal byte encoding must never need it.
- BACHI_BOS — beginning of sequence.
- BACHI_EOS — end of sequence.
- BACHI_PAD — padding.
- BACHI_USER — user message boundary marker.
- BACHI_ASSISTANT — assistant message boundary marker.
- BACHI_SYSTEM — system message boundary marker.

The exact numeric IDs must be constants in the format specification and covered by tests before implementation. Do not silently renumber them after a model has been trained.

## 4. Training algorithm

1. Read corpus files as byte streams and validate UTF-8 at ingestion boundaries. Report malformed input; do not silently replace bytes.
2. Apply a documented, versioned pre-tokenization rule. Initial rule: split on ASCII whitespace while preserving every whitespace byte as part of a segment. Do not lowercase, strip punctuation, or normalize Unicode.
3. Initialize each segment as a sequence of byte IDs.
4. Count adjacent token-pair frequencies across the training corpus.
5. Repeatedly merge the highest-frequency pair, using a deterministic tie-break (lexicographic pair of token IDs).
6. Assign each newly merged token the next ID and store its exact byte expansion.
7. Stop at the configured vocabulary target or when no pair occurs more than once.
8. Save the ordered merge table and metadata. Training must be reproducible for the same corpus bytes, settings, and implementation version.

The first implementation should prioritize correctness and bounded memory over training speed. A later optimization must preserve identical merge results.

## 5. Runtime API requirements

Provide a small C++20 API independent of Android UI:
- encode(bytes, options) -> token_ids
- decode(token_ids, options) -> bytes
- load_vocab(path_or_buffer) -> status
- save_vocab(path_or_buffer) -> status
- get_vocab_info() -> metadata

Runtime requirements:
- No network access.
- No external tokenizer or inference library.
- No global mutable tokenizer state.
- Explicit error codes for invalid vocabulary, invalid token ID, malformed UTF-8 at text-facing boundaries, and insufficient output capacity.
- Caller-controlled limits and predictable memory use.
- Thread-safe read-only encoding/decoding after a vocabulary is loaded.

The initial BPE API is a C++ interface in `include/bachi/bpe.hpp`; public C ABI additions remain deferred until the serialization and ownership model are stable.

## 6. Vocabulary file format

Define a versioned binary format, tentatively .bpe:
- Magic bytes and format version.
- Byte-order marker or explicitly specified endianness.
- Vocabulary size and special-token registry.
- Pre-tokenization rule identifier and version.
- Ordered merge records.
- Token byte expansions or sufficient deterministic data to reconstruct them.
- Integrity checksum.
- Strict bounds checks before allocation.

Never load arbitrary lengths from a file without validating limits. Reject unknown major format versions. A tokenizer vocabulary is not a neural-network model and must not be mislabeled as a .bachi model.

## 7. Required tests

- All 256 individual byte values round-trip through byte fallback.
- Empty input.
- ASCII text, punctuation, repeated spaces, tabs, and newlines.
- English and mixed-case text.
- Hindi Devanagari text.
- Bengali text.
- Emoji and multi-byte Unicode symbols.
- Mixed scripts and combining marks.
- Long input at and beyond configured limits.
- Unknown/out-of-range token IDs.
- Corrupt, truncated, oversized, and unsupported-version vocabulary files.
- Deterministic training: same corpus and settings produce byte-identical vocabulary files.
- Encode/decode round-trip: valid UTF-8 input returns identical original bytes.

## 8. Milestone acceptance criteria

M3 is complete only when:
1. The tokenizer is implemented in the Bachi Engine repository using C++20.
2. Host unit tests pass, including multilingual and byte-fallback cases.
3. Vocabulary save/load tests pass, including corruption rejection.
4. Android ARM64 build succeeds with 16 KB alignment preserved.
5. A small self-created sample corpus can train a vocabulary from scratch.
6. No pretrained tokenizer, vocabulary, weights, or external inference engine is included.

## 9. Explicit non-goals

M3 does not implement:
- A neural network or text generation.
- Training of model weights.
- A pretrained vocabulary or pretrained tokenizer.
- Internet or cloud inference.
- A claim that a tokenizer alone makes Bachi AI conversational.

## 10. Dependency gate

Do not begin M3 implementation until M2 has:
- A successful APK build with launcher icon.
- Installation and launch on the Redmi A4 5G.
- Offline smoke test in Airplane Mode.
- Verified runtime diagnostics and JNI ping on-device.

After M2 acceptance, implement M3 in small reviewable commits: byte fallback and round-trip (done), BPE trainer and in-memory encode/decode (done), versioned vocabulary serialization (implemented; CI pending), then Android ARM64 verification.