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

Halo's raw-text preparation called the HF tokenizer once per document and then made a second dataset pass to drop rows the tokenizer rejected. The new fast path in `halo/data/preprocessed/tokenization.py` keeps the same kept-row filter, trailing EOS and row order, but computes the kept-row mask directly on the Arrow column with `pyarrow.compute` (valid and non-empty), hands that column to `gigatoken` as a zero-copy awkward view over the same Arrow buffers (`ak.from_arrow` on the chunked column, built from the fast backend tokenizer, `encode_batch(..., parallel=True)` explicitly), reads the encoder's offset/content buffers directly, inserts the EOS with a vectorized mask, and assembles the packed `input_ids` (int32) and `attention_mask` (int8) columns as Arrow. There is no subprocess, no temp file, and no Python string materialization — profiling the pinned sample showed materializing the column as Python strings alone cost about 2.4s, and a parquet round-trip through a child process cost more than the encode itself (about 0.4s). The output is unchanged: every `input_ids` row, `attention_mask` and row order is identical. Chat and VLM paths still use the per-row map and filter; if the optional native path is unavailable (missing dependency, no fast tokenizer backend, or called inside a multiprocessing worker), the code falls back to the reference map.

## Result

Whole pinned FineWeb-Edu sample, Nemotron 3.5 Lightning tokenizer, 16 pinned CPUs, 3 interleaved repeats after one discarded warm-up per side:

- Baseline: **3,736,259.2 text-tokens/s**
- With this change: **28,164,401.3 text-tokens/s**
- Speedup: **7.538x (+653.8%)**
- Checks: `inputs ok`, `batch_digests ok` on every repeat

Measured point: `whole sample` - 3,736,259.2 -> 28,164,401.3 text-tokens/s. The tokenize stage falls from 28.0s to 3.7s (median of the three repeats). The measured head commit is `46c3c77a`; the final code is on branch `opt-nemotron`.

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
