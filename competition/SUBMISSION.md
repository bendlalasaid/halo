# Submission

## Track

- Track: `opt-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Category: `tokenization`
- Reference row: `nemotron-3.5-lightning-tokenization-cpu16`
- Best-use tracks: `modal`
- Team lead: @bendlalasaid
- Branch of the public fork that holds the final code: `opt-nemotron`
- Writeup: <https://huggingface.co/spaces/benzaid/halo-tokenization>
- Live demo: <https://boite412--halo-tokenize-demo.us-east.modal.run>

## What changed and why

Halo's raw-text preparation called the HF tokenizer once per document and then made a second dataset pass to drop rows the tokenizer rejected. The new fast path in `halo/data/preprocessed/tokenization.py` keeps the same kept-row filter, trailing EOS and row order, but filters null rows on the Arrow column and hands it to `gigatoken` as a string array built directly from the column's own Arrow buffers, instead of `ak.from_arrow`, which recopies the text. Empty strings encode to nothing and their rows are dropped afterwards, which is the same set the reference path rejects. It reads the encoder's offset and token buffers directly, inserts the EOS with a vectorized mask, and assembles the packed `input_ids` (int32) and `attention_mask` (int8) columns as Arrow. The result `Dataset` is given the fingerprint that `Dataset.map` would derive from the input fingerprint and the transform, rather than re-hashing the whole output.

There is no subprocess, no temp file and no Python string materialization. Profiling the pinned sample inside the reference kit showed where the earlier versions' time went: `ak.from_arrow`'s recopy of the text cost about 1.5 s, building the result `Dataset` about 0.3 s, and the encoding itself about 0.3 s. The output is unchanged: every `input_ids` row, `attention_mask` and row order is identical. Chat and VLM paths still use the per-row map and filter; if the optional native path is unavailable (missing dependency, no fast tokenizer backend, or called inside a multiprocessing worker), the code falls back to the reference map.

## Result

Whole pinned FineWeb-Edu sample, Nemotron 3.5 Lightning tokenizer, 16 pinned CPUs, 3 interleaved repeats after one discarded warm-up per side:

- Baseline: **3,665,205.6 text-tokens/s**
- With this change: **78,287,925.8 text-tokens/s**
- Speedup: **21.360x (+2036.0%)**
- Checks: `inputs ok`, `batch_digests ok` on every repeat

Measured point: `whole sample` - 3,665,205.6 -> 78,287,925.8 text-tokens/s. The tokenize stage falls from 28.6s to 1.3s (median of the three repeats). The measured head commit is `7304a04f`; the final code is on branch `opt-nemotron`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-tokenization-cpu16
```

The full base-vs-head comparison:

```bash
python scripts/benchmarks/reference/compare.py run nemotron-3.5-lightning-tokenization-cpu16 \
  --base e4048dd7cbbfbc71dacf58281fa0f9063675af9f --repeats 3
python scripts/benchmarks/reference/compare.py report <root>/results/nemotron-3.5-lightning-tokenization-cpu16
```

The row is CPU-only: 16 pinned CPUs, 1 declared GPU (idle), recorded hardware H100. A cold run of the command took 2.5 minutes in the official image.

## What it builds on

Nothing beyond the Halo base commit and the libraries and data named in the writeup: Hugging Face `datasets`, `tokenizers` and `transformers`, the Nemotron 3.5 Lightning tokenizer, FineWeb-Edu `sample-10BT`, the `gigatoken` native Rust batch encoder, and `awkward`, `pyarrow` and `numpy` for the Arrow assembly. Modal ran the official image and hosts the live demo.

## Limits

Only the raw-text packed path (`pack_sequences` and `append_eos`). Chat and VLM paths keep the per-row map and filter. The fast path uses the optional `gigatoken`, `awkward`, `pyarrow` and `numpy` packages in-process; if any is missing, the tokenizer has no fast backend, or the call happens inside a multiprocessing worker, it falls back to the reference map. The gain comes from the native Rust batch encoder and fewer Python calls, so it shrinks on small corpora or when tokenization is already I/O-bound. `attention_mask` is still written; output schema and row order are unchanged. No GPU work is measured.

## Acknowledgment

- Rules read and accepted by: @bendlalasaid, 2026-12-01

## After the measurement

Later commits on this branch only change these competition files, add the trajectory archive and the X post link, and remove `halo/data/preprocessed/native_encode.py`, an earlier encoder that the fast path never imported. The fast path itself is the code that was measured.