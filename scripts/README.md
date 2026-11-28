# PDF preprocessing for mathematical books

`prepare_math_pdf.py` converts a scanned mathematical PDF into Markdown that
RAGU can consume. RAGU itself accepts text, not PDF, OCR, or page images.

The converter:

- renders every page to an image and does not trust broken PDF font mappings;
- sends the page to a local Ollama vision model;
- writes ordinary text as Markdown and mathematical expressions as LaTeX;
- describes visible graphs, schemes, and illustrations;
- saves crops of detected figures and the original page image;
- writes one Markdown file per page and a combined `book.md`;
- records metadata in `manifest.json`;
- saves raw model responses in `raw_ollama/`;
- creates `review_queue.json` for failed pages and model warnings.

## Recommended model for RTX 3060 12 GB

Use `qwen3-vl:8b`. The Ollama package is about 6 GB and the 8B vision model
fits into a 12 GB RTX 3060 with one page per request and a reduced image size.
Do not use the 30B or larger variants on this GPU.

On the machine with the GPU:

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull qwen3-vl:8b
ollama run qwen3-vl:8b
```

Keep Ollama running. The default endpoint is `http://localhost:11434`.

If the PDF and repository are on another machine, the safer option is an SSH
tunnel. On the preprocessing machine run:

```bash
ssh -N -L 11434:localhost:11434 user@GPU_HOST
```

Then use the normal command with the default `--ollama-url`. Alternatively,
configure Ollama to listen on the GPU machine's network interface and pass
`--ollama-url http://GPU_HOST:11434`; restrict access with a firewall and do
not expose the endpoint directly to the public internet.

## Installation

On the preprocessing machine:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
sudo apt install poppler-utils
```

## Run

```bash
python scripts/prepare_math_pdf.py \
  "/path/to/book.pdf" \
  --output-dir "./working/math_book" \
  --model qwen3-vl:8b \
  --dpi 300 \
  --max-image-side 1800
```

For a test run, process only a few pages first:

```bash
python scripts/prepare_math_pdf.py \
  "book.pdf" \
  --output-dir "./working/math_book_test" \
  --first-page 35 \
  --last-page 40
```

The resulting corpus is:

```text
working/math_book/ragu_docs/book.md
```

Use `working/math_book/ragu_docs` as the input directory for RAGU. Inspect
`review_queue.json`, `raw_ollama/`, and the rendered page images before
indexing. The model is instructed to use `\(x_i\)`, `\(x^1\)`, `\(f(x)\)`,
`\(\alpha\)`, and `\(x \to y\)` instead of damaged Unicode glyphs.
