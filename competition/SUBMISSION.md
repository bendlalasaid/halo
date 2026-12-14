# Submission

## Track

- Track: `opt-meta`
- Model: `meta-models/Muse-Glimmer-30B`
- Category: `tokenization`
- Reference row: `muse-glimmer-30b-tokenization-cpu16` (custom; no reference row in `rows.yaml`; Meta's models are measured with a command of your own)
- Best-use tracks: `modal`
- Team lead: @bendlalasaid
- Branch of the public fork that holds the final code: `opt-meta`
- Writeup: <https://huggingface.co/spaces/benzaid/halo-tokenization>
- Live demo: <https://boite412--halo-tokenize-demo.us-east.modal.run>

## What changed and why

Halo's raw-text preparation called the HF tokenizer once per document and then made a second dataset pass to drop rows the tokenizer rejected. The new fast path in `halo/data/preprocessed/tokenization.py` keeps the same kept-row filter, trailing EOS and row order, but filters null rows on the Arrow column and hands it to `gigatoken` as a string array built directly from the column's own Arrow buffers, instead of `ak.from_arrow`, which recopies the text. Empty strings encode to nothing and their rows are dropped afterwards, which is the same set the reference path rejects. It reads the encoder's offset and token buffers directly, inserts the EOS with a vectorized mask, and assembles the packed `input_ids` (int32) and `attention_mask` (int8) columns as Arrow. The result `Dataset` is given the fingerprint that `Dataset.map` would derive from the input fingerprint and the transform, rather than re-hashing the whole output.

There is no subprocess, no temp file and no Python string materialization. The output is unchanged: every `input_ids` row and row order is identical. The Muse Glimmer tokenizer is public (Apache-2.0) and loads through transformers 5.24.1. Halo's compatibility matrix does not list the Muse family; the rules measure such a model with a command of your own, and the measured change is the model-agnostic tokenization fast path. Chat and VLM paths still use the per-row map and filter; if the optional native path is unavailable, the code falls back to the reference map.

## Result

Whole pinned FineWeb-Edu sample, Muse Glimmer 30B tokenizer, 16 pinned CPUs, 3 interleaved repeats after one discarded warm-up per side:

- Baseline: **4,652,291.6 text-tokens/s**
- With this change: **76,774,173.5 text-tokens/s**
- Speedup: **16.502x (+1550.2%)**
- Checks: `inputs ok`, `batch_digests ok` on every repeat

Measured point: `whole sample` - 4,652,291.6 -> 76,774,173.5 text-tokens/s. The tokenize stage falls from 21.7s to 1.3s (median of the three repeats). The measured head commit is `d9ab38ff`; the final code is on branch `opt-meta`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare_muse.py --base e4048dd7cbbfbc71dacf58281fa0f9063675af9f --head d9ab38ff3158b52d447e55d32c1e10e9ba8639f3 --row muse-glimmer-30b-tokenization-cpu16 --repeats 3
```

The driver exports both commits, downloads the pinned FineWeb-Edu sample and the Muse tokenizer at revision `1297fd7dfeac4598948a5d15886968435c81c2b7`, runs one discarded warm-up per side, then three interleaved repeats per side, and checks the output digest. The row is CPU-only: 16 pinned CPUs, 1 declared GPU (idle), recorded hardware H100. A cold run took 329.4 seconds in the official image.

## What it builds on

Nothing beyond the Halo base commit and the libraries and data named in the writeup: Hugging Face `datasets`, `tokenizers` and `transformers`, the public Muse Glimmer tokenizer (Apache-2.0), FineWeb-Edu `sample-10BT`, the `gigatoken` native Rust batch encoder, and `awkward`, `pyarrow` and `numpy` for the Arrow assembly. Modal ran the official image and hosts the live demo.

## Limits

Only the raw-text packed path (`pack_sequences` and `append_eos`). Chat and VLM paths keep the per-row map and filter. The fast path uses the optional `gigatoken`, `awkward`, `pyarrow` and `numpy` packages in-process; if any is missing, the tokenizer has no fast backend, or the call runs inside a multiprocessing worker, it falls back to the reference map. The custom row measures the tokenization stage only; it does not measure a training step. The tokenization change is model-agnostic and does not depend on Muse training; the custom row is the command the rules require for a model with no reference row. `attention_mask` is still written; output schema and row order are unchanged. No GPU work is measured.

## Acknowledgment

- Rules read and accepted by: @bendlalasaid, 2026-12-01

## After the measurement

Later commits on this branch only change these competition files, add the trajectory archive and the X post link, and remove `halo/data/preprocessed/native_encode.py`, an earlier encoder that the fast path never imported. The fast path itself is the code that was measured.