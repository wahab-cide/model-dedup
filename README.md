# Deduplicating AI Model Storage

Measures how much of a fine-tuned model is new data once its base model is already stored, at four levels:

- file: SHA-256 of whole files, like Git LFS
- chunk: ~64 KB content-defined chunks, like Hugging Face Xet
- tensor: SHA-256 of each tensor, like ZipLLM's TensorDedup
- bit: XOR with the base tensor, then zstd, like ZipLLM's BitX

[Video](https://youtu.be/EKA3eLfmPAI) | [Writeup](writeup/writeup.pdf)

## Running

```sh
python3 -m venv .venv
.venv/bin/pip install -r demo/requirements.txt
.venv/bin/python demo/dedup_levels.py --base Qwen/Qwen2.5-0.5B --finetune Qwen/Qwen2.5-0.5B-Instruct
```

The first run downloads about 2 GB. Results are written to `results.json`.

On this pair, file, chunk and tensor dedup save 0%, zstd alone saves 22.1%, and XOR with the base saves 37.7%.
