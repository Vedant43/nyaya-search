# Embedding on a Kaggle GPU

`kaggle/embed_corpus.py` embeds the prepared chunks on a Kaggle GPU. The local
`nyaya-build load` command checks the embedding stamp and row order before
importing the vectors into PostgreSQL.

For each model, the output folder `<model-dir>` (the model name with `/`
replaced by `__`, e.g. `Qwen__Qwen3-Embedding-0.6B`) holds:

| File | What it is |
| --- | --- |
| `vectors/<year>.npy` | float32 (n, dim), normalised, rows in chunks-file order |
| `vectors/<year>.ids.txt` | the n chunk IDs, one per line |
| `vectors/<year>.sha1.txt` | SHA-1 of each embedded text |
| `state/embed_<year>.json` | the embed stamp: model, revision, dim, n, rows hash |
| `vectors/reference/passages.json`, `vectors.npy` | 5 chunks and their vectors, for `startup_check` |
| `embed_report.json` | GPU, package versions, seconds, chunks/s, peak VRAM |

Each input contains its header, a blank line, and the passage text
(`nyaya.models.encoders.document_text`). The GPU embeddings use fp16 and are
normalised. The script is self-contained and the tests verify the resulting
files against the local loader.

The models and revisions come from `config/settings.toml`: `[embed]` and
`[embed.alternatives."BAAI/bge-m3"]`.

## 1. Credentials

Put the Kaggle API token in `.env` (it is git-ignored). Either form works:

```
KAGGLE_API_TOKEN=KGAT_...                 # a token from kaggle.com/settings/api
# or the legacy pair
KAGGLE_USERNAME=<user>
KAGGLE_KEY=<32 hex digits, or a KGAT_ token>
```

`kaggle/push.py` reads them from the environment or `--env-file` (default:
the repository's `.env`) and never prints them. Running kernels with internet
access needs a phone-verified Kaggle account.

```
uv sync --extra dev --extra eval --extra kaggle
```

## 2. Upload the chunk files (a private dataset)

```
uv run python kaggle/push.py dataset --years 2025
```

This copies `build/chunks/2025.jsonl` into a temporary folder and creates the
private dataset `<user>/nyaya-search-chunks-2025` (license CC BY 4.0, as the
source data), or uploads a new version if it exists. `--build DIR` reads
another build directory; `--slug` names the dataset.

Check first that the year's parse-chunk stage finished (`build/state/parse_<year>.json`
exists and the chunk count in it matches `wc -l build/chunks/<year>.jsonl`).

## 3. Push and run the kernel (private, T4 GPU)

```
uv run python kaggle/push.py kernel --dataset <user>/nyaya-search-chunks-2025 --years 2025 --model Qwen/Qwen3-Embedding-0.6B
```

This pushes `embed_corpus.py` as the private script kernel
`<user>/nyaya-search-embed`, with:

* the dataset attached (it appears under `/kaggle/input/`);
* accelerator `NvidiaTeslaT4` (free tier; `--machine` changes it);
* internet on (model weights from Hugging Face; `sentence-transformers` and
  `transformers` pinned to the versions in `uv.lock`, without touching
  Kaggle's torch);
* one run per model: every configured model by default, or `--model NAME`
  (repeatable). `--batch` and `--token-budget` tune the batching
  (default 32 chunks, 32k tokens per forward pass); `--timeout` caps the
  session in seconds.

Pushing again with the same slug makes and runs a new version.

**By hand in the Kaggle UI instead:** create a notebook, Settings >
Accelerator > GPU T4 x1, Internet on, Add Input > your dataset, upload
`embed_corpus.py`, and run

```
!pip install -q sentence-transformers==6.3.0 transformers==5.22.2
!python embed_corpus.py --model BAAI/bge-m3 --revision 5617a9f61b028005a4858fdac845db406aefb181 --dim 1024 --years 2025
```

Outputs go to `/kaggle/working/<model-dir>/`.

## 4. Wait for it

```
uv run python kaggle/push.py status --kernel <user>/nyaya-search-embed --wait
```

States: `queued`, `running`, then `complete` or `error` (exit code 1).

## 5. Download the output

```
uv run python kaggle/push.py download --kernel <user>/nyaya-search-embed --out kaggle_out
```

`kaggle_out/` is git-ignored. It holds one `<model-dir>` per model and the
kernel log. Read `embed_report.json` for time, chunks/s and VRAM.

## 6. Use the vectors

**Load an index version.** Copy the model's files into the build directory
the chunks came from, then load. If you run batches for different years, copy
each batch's year-specific files without replacing the other years. The loader
reports missing files and mismatches in the model or the chunk fingerprint.

```
cp -r kaggle_out/Qwen__Qwen3-Embedding-0.6B/vectors kaggle_out/Qwen__Qwen3-Embedding-0.6B/state build/
uv run nyaya-build load --version <name> --years 2025
```

For an existing index with saved 2025 vectors, upload and embed only the new
years. For example, `--years 2021-2024` covers the missing part of a 2021–2025
index. Use a distinct dataset and kernel `--slug` for each batch, and download
each kernel to its own folder. From the downloaded model directory, copy the
new years' files into the existing build:

```bash
batch=kaggle_out/sc-2021-2024/Qwen__Qwen3-Embedding-0.6B
cp "$batch"/vectors/*.{npy,ids.txt,sha1.txt} build/vectors/
cp "$batch"/state/embed_*.json build/state/
uv run nyaya-build load --years 2021-2025 --version sc-2021-2025
uv run nyaya-build activate --version sc-2021-2025
```

To load the bge-m3 vectors, first set `[embed]` to the bge-m3 values from
`[embed.alternatives."BAAI/bge-m3"]` (the loader records `embed.model`, the API
embeds queries with it, and `startup_check` compares the reference vectors
against it).

**Compare models without loading** (`scripts/select_models.py`, in memory,
CPU for queries and the reranker by default):

```
uv run python scripts/select_models.py --year 2025 \
    --vectors Qwen/Qwen3-Embedding-0.6B=kaggle_out/Qwen__Qwen3-Embedding-0.6B \
    --vectors BAAI/bge-m3=kaggle_out/BAAI__bge-m3
```

Before scoring, each model's reference vectors are checked against the local
embedder (cosine at least `encoder_check.min_cosine`).
