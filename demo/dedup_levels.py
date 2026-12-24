#!/usr/bin/env python3
"""
How much of a fine-tuned model is actually new data?

Takes a base model and a fine-tune of it (both safetensors) and works out how
many extra bytes the fine-tune costs to store, assuming the base is already
stored. It tries four approaches, each one finer-grained than the last:

  1. whole files     - what Git LFS does
  2. chunks          - what Hugging Face's Xet does (content-defined chunking)
  3. tensors         - ZipLLM's TensorDedup
  4. XOR + zstd      - ZipLLM's BitX

Example:
  python dedup_levels.py --base Qwen/Qwen2.5-0.5B --finetune Qwen/Qwen2.5-0.5B-Instruct --pause
"""

import argparse
import hashlib
import json
import mmap
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np
import zstandard as zstd

try:
    import fastcdc
except ImportError:
    fastcdc = None

# Big tensors get hashed in pieces this size so we never hold a huge copy in memory.
SLICE = 16 * 1024 * 1024

# Number of 1 bits in every possible byte. Indexing into this is a fast popcount.
POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

ITEMSIZE = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "I8": 1, "U8": 1,
            "I16": 2, "I32": 4, "I64": 8, "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1}

# How each float format splits its bits, starting from the top bit.
LAYOUT = {
    "BF16": [("sign", 1), ("exponent", 8), ("mantissa", 7)],
    "F16": [("sign", 1), ("exponent", 5), ("mantissa", 10)],
    "F32": [("sign", 1), ("exponent", 8), ("mantissa", 23)],
}


# Terminal formatting. Colors are skipped if output isn't a terminal.

USE_COLOR = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None


def c(text, code):
    return f"\033[{code}m{text}\033[0m" if USE_COLOR else str(text)


def bold(t): return c(t, "1")
def dim(t): return c(t, "2")
def green(t): return c(t, "32")
def red(t): return c(t, "31")
def cyan(t): return c(t, "36")
def yellow(t): return c(t, "33")


def human(n):
    n = float(n)
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if abs(n) < 1000 or unit == "TB":
            return f"{n:,.0f} {unit}" if unit == "B" else f"{n:,.2f} {unit}"
        n /= 1000
    return f"{n:.2f}"


def pct(part, whole):
    return 100.0 * part / whole if whole else 0.0


def header(title, subtitle=""):
    print()
    print(bold(cyan("━" * 72)))
    print(bold(cyan(title)))
    if subtitle:
        print(dim(subtitle))
    print(bold(cyan("━" * 72)))


def pause(args, msg="press Enter to continue"):
    # Used while recording, so I can talk over each level before moving on.
    if args.pause:
        input(dim(f"\n  [{msg}] "))


def bar(fraction, width=40):
    fraction = max(0.0, min(1.0, fraction))
    filled = int(round(fraction * width))
    return "█" * filled + "░" * (width - filled)


# Loading models

def resolve(model, cache_dir=None):
    """Accepts either a local folder or a Hugging Face repo id."""
    p = Path(model).expanduser()
    if p.exists():
        return p
    # HF's download progress bars print over the demo output, so turn them off.
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    from huggingface_hub import snapshot_download
    print(dim(f"  loading {model} from Hugging Face (cached after the first download)..."))
    # Only the weights and config are needed, not the tokenizer or README.
    local = snapshot_download(repo_id=model, cache_dir=cache_dir,
                              allow_patterns=["*.safetensors", "*.json"])
    return Path(local)


class Model:
    """
    A model stored as one or more .safetensors files.

    A safetensors file is: 8 bytes giving the header length, then a JSON header,
    then all the tensor data back to back. The header says where each tensor's
    bytes start and end, which is exactly what TensorDedup needs.
    """

    def __init__(self, directory, label):
        self.dir = Path(directory)
        self.label = label
        self.files = sorted(self.dir.glob("*.safetensors"))
        if not self.files:
            sys.exit(f"no .safetensors files found in {self.dir}")
        self.tensors = {}
        self.header_bytes = 0
        self._maps = {}
        for f in self.files:
            with open(f, "rb") as fh:
                (n,) = struct.unpack("<Q", fh.read(8))
                hdr = json.loads(fh.read(n))
            self.header_bytes += 8 + n
            # Offsets in the header are relative to where the data starts.
            base = 8 + n
            for name, info in hdr.items():
                if name == "__metadata__":
                    continue
                s, e = info["data_offsets"]
                self.tensors[name] = dict(file=f, dtype=info["dtype"],
                                          shape=tuple(info["shape"]),
                                          start=base + s, end=base + e)

    @property
    def size(self):
        return sum(f.stat().st_size for f in self.files)

    def buf(self, f):
        # mmap so a 1 GB file isn't read into memory all at once.
        if f not in self._maps:
            fh = open(f, "rb")
            self._maps[f] = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        return self._maps[f]

    def tensor_bytes(self, name):
        t = self.tensors[name]
        return memoryview(self.buf(t["file"]))[t["start"]:t["end"]]


def sha256_file(path, flip_at=None):
    """Hash a whole file. If flip_at is set, flip one byte there first (for the demo)."""
    h = hashlib.sha256()
    pos = 0
    with open(path, "rb") as fh:
        while True:
            block = fh.read(SLICE)
            if not block:
                break
            if flip_at is not None and pos <= flip_at < pos + len(block):
                b = bytearray(block)
                b[flip_at - pos] ^= 0x01
                block = bytes(b)
            h.update(block)
            pos += len(block)
    return h.hexdigest()


def sha256_view(view):
    h = hashlib.sha256()
    for i in range(0, len(view), SLICE):
        h.update(view[i:i + SLICE])
    return h.hexdigest()


# Level 1: whole files, like Git LFS

def level_file(base, ft, args):
    header("LEVEL 1 · FILE   (Git LFS: one SHA-256 per file)",
           "A file is shared only if every single byte is identical.")
    base_hashes = {}
    for f in base.files:
        base_hashes[sha256_file(f)] = f.name

    # A fine-tune file is free only if its hash matches a base file exactly.
    stored = 0
    for f in ft.files:
        h = sha256_file(f)
        hit = h in base_hashes
        print(f"  {ft.label:>9} {f.name:<34} sha256 {h[:16]}…  "
              + (green("MATCH → shared") if hit else red("NEW → stored in full")))
        if not hit:
            stored += f.stat().st_size

    # Show how fragile this is: change one byte and the hash is unrecognizable.
    f0 = base.files[0]
    mid = f0.stat().st_size // 2
    h_orig = sha256_file(f0)
    h_flip = sha256_file(f0, flip_at=mid)
    print()
    print(f"  flip ONE byte (offset {mid:,}) in {f0.name} ({human(f0.stat().st_size)}):")
    print(f"    before  {h_orig[:32]}…")
    print(f"    after   {yellow(h_flip[:32])}…   ← completely different")
    print(f"  → to Git LFS, a 1-byte edit is a brand-new {human(f0.stat().st_size)} file.")
    print()
    print(f"  fine-tune needs {bold(human(stored))} of new storage "
          f"({pct(ft.size - stored, ft.size):.1f}% saved)")
    return stored


# Level 2: content-defined chunks, like Hugging Face Xet

def chunk_file(path, avg):
    # FastCDC picks boundaries from the content itself, so inserting bytes
    # only disturbs nearby chunks. Min is avg/4 and max is avg*4.
    with open(path, "rb") as fh:
        m = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        for ch in fastcdc.fastcdc(m, avg // 4, avg, avg * 4, hf=hashlib.sha256):
            yield ch.hash, ch.length


def level_chunk(base, ft, args):
    avg = args.chunk_kb * 1024
    header(f"LEVEL 2 · CHUNK  (Hugging Face Xet: content-defined chunks, ~{args.chunk_kb} KB)",
           "A rolling hash picks chunk boundaries from the content; identical chunks are stored once.")
    if fastcdc is None:
        print(red("  fastcdc is not installed: pip install fastcdc"))
        return None
    t = time.time()

    # Every chunk hash in the base. This set plays the role of the fingerprint index.
    base_chunks = set()
    n_base = 0
    for f in base.files:
        for h, _ in chunk_file(f, avg):
            base_chunks.add(h)
            n_base += 1

    # Any fine-tune chunk we've already seen is free; everything else is new.
    seen = set(base_chunks)
    n_ft = shared = shared_bytes = 0
    stored = 0
    for f in ft.files:
        for h, length in chunk_file(f, avg):
            n_ft += 1
            if h in seen:
                shared += 1
                shared_bytes += length
            else:
                stored += length
                seen.add(h)
    dt = time.time() - t

    print(f"  base chunks:       {n_base:>10,}")
    print(f"  fine-tune chunks:  {n_ft:>10,}")
    print(f"  shared with base:  {shared:>10,}  ({pct(shared, n_ft):.2f}% of chunks)")
    print(f"  chunked {human(base.size + ft.size)} in {dt:.1f}s")
    print()
    print(f"  shared  {green(bar(pct(shared_bytes, ft.size) / 100))}  {pct(shared_bytes, ft.size):5.1f}%")
    print()
    print(f"  fine-tune needs {bold(human(stored))} of new storage "
          f"({pct(ft.size - stored, ft.size):.1f}% saved), "
          f"tracked as {n_ft:,} chunk hashes")
    return stored, n_ft


# Level 3: whole tensors, like ZipLLM's TensorDedup

def level_tensor(base, ft, args):
    header("LEVEL 3 · TENSOR (ZipLLM TensorDedup: one SHA-256 per tensor)",
           "Boundaries come from the safetensors header, so no rolling hash is needed.")

    # Same idea as chunking, but the units are tensors instead of 64 KB pieces.
    base_hash = {name: sha256_view(base.tensor_bytes(name)) for name in base.tensors}
    base_set = set(base_hash.values())
    identical, changed = [], []
    for name in ft.tensors:
        h = sha256_view(ft.tensor_bytes(name))
        (identical if h in base_set else changed).append(name)

    nbytes = lambda m, n: m.tensors[n]["end"] - m.tensors[n]["start"]
    same_bytes = sum(nbytes(ft, n) for n in identical)
    stored = ft.size - same_bytes  # changed tensors plus the header

    print(f"  tensors in fine-tune:   {len(ft.tensors):>6,}")
    print(f"  identical to the base:  {len(identical):>6,}  "
          f"({pct(len(identical), len(ft.tensors)):.1f}% of tensors, "
          f"{pct(same_bytes, ft.size):.1f}% of bytes)")
    print(f"  changed:                {len(changed):>6,}")
    if identical:
        print(dim("  e.g. identical: " + ", ".join(identical[:3])))
    if changed:
        print(dim("  e.g. changed:   " + ", ".join(changed[:3])))
    print()
    print(f"  fine-tune needs {bold(human(stored))} of new storage "
          f"({pct(ft.size - stored, ft.size):.1f}% saved), "
          f"tracked as {len(ft.tensors):,} tensor hashes")
    return stored, changed, identical


# Level 4: XOR against the base, then compress, like ZipLLM's BitX

def bit_position_counts(x_bytes, itemsize):
    """For each bit position (0 = lowest), how many weights have that bit flipped."""
    dt = {2: "<u2", 4: "<u4"}[itemsize]
    words = np.frombuffer(x_bytes, dtype=dt)
    counts = np.zeros(itemsize * 8, dtype=np.int64)
    for b in range(itemsize * 8):
        counts[b] = int(np.count_nonzero((words >> b) & 1))
    return counts


def level_bitx(base, ft, changed, args):
    header("LEVEL 4 · BIT    (ZipLLM BitX: XOR with the base tensor, then zstd)",
           "Fine-tuning nudges weights slightly, so most XOR bits are 0 and compress well.")
    cctx = zstd.ZstdCompressor(level=args.zstd_level)
    dctx = zstd.ZstdDecompressor()
    total_bits = diff_bits = elements = 0
    xor_stored = plain_stored = 0
    unmatched = 0
    pos_counts = {}
    pos_elems = {}
    verified = 0
    t = time.time()

    for i, name in enumerate(changed):
        tf = ft.tensors[name]
        tb = base.tensors.get(name)
        data = ft.tensor_bytes(name)

        # Baseline for comparison: just compress the fine-tune tensor on its own.
        plain = cctx.compress(data)
        plain_stored += len(plain)

        # XOR only makes sense against the matching tensor in the base.
        # If there isn't one, fall back to storing it compressed.
        if not tb or tb["dtype"] != tf["dtype"] or tb["shape"] != tf["shape"]:
            unmatched += 1
            xor_stored += len(plain)
            continue

        # Bits that didn't change come out as 0.
        a = np.frombuffer(base.tensor_bytes(name), dtype=np.uint8)
        b = np.frombuffer(data, dtype=np.uint8)
        x = np.bitwise_xor(a, b)

        diff_bits += int(POPCOUNT[x].sum(dtype=np.int64))
        total_bits += x.size * 8
        isz = ITEMSIZE.get(tf["dtype"], 1)
        elements += x.size // isz

        # Break the flipped bits down into sign / exponent / mantissa.
        if tf["dtype"] in LAYOUT:
            cnt = bit_position_counts(x.tobytes(), isz)
            pos_counts[tf["dtype"]] = pos_counts.get(tf["dtype"], 0) + cnt
            pos_elems[tf["dtype"]] = pos_elems.get(tf["dtype"], 0) + x.size // isz

        # A mostly-zero XOR compresses far better than the weights themselves.
        delta = cctx.compress(x.tobytes())
        xor_stored += len(delta)

        # Make sure we can get the fine-tune back: base XOR delta should equal it exactly.
        if not args.skip_verify:
            restored = np.bitwise_xor(
                a, np.frombuffer(dctx.decompress(delta), dtype=np.uint8))
            if hashlib.sha256(restored.tobytes()).digest() != hashlib.sha256(data).digest():
                sys.exit(red(f"  restore FAILED for {name}"))
            verified += 1

        if args.verbose:
            print(dim(f"  [{i+1}/{len(changed)}] {name}: "
                      f"{human(len(data))} → {human(len(delta))}"))
    dt = time.time() - t

    zero_frac = 1 - diff_bits / total_bits if total_bits else 0
    print(f"  XOR bits that are 0:   {green(bar(zero_frac))}  {100*zero_frac:5.1f}%")
    if elements:
        print(f"  bit distance:          {diff_bits/elements:.2f} differing bits per weight "
              f"(paper: same family ≈ 3.5–6, different family > 6)")
    for dtype, cnt in pos_counts.items():
        n = pos_elems[dtype]
        print()
        print(f"  which bits change? ({dtype}, {n:,} weights; % of weights where the bit differs)")
        bit = len(cnt) - 1
        for field, width in LAYOUT[dtype]:
            rates = [100.0 * cnt[bit - k] / n for k in range(width)]
            bit -= width
            avg = sum(rates) / width
            print(f"    {field:<9} {width:>2} bits  {bar(avg / 100, 30)}  avg {avg:5.1f}%"
                  f"   (per bit: {' '.join(f'{r:.0f}' for r in rates)})")
    print()
    print(f"  zstd on the fine-tune alone:      {human(plain_stored)}")
    print(f"  zstd on XOR(fine-tune, base):     {human(xor_stored)}")
    if unmatched:
        print(dim(f"  ({unmatched} tensors had no matching base tensor; stored compressed)"))
    if not args.skip_verify:
        print(green(f"  ✓ restored all {verified} tensors as base ⊕ delta: byte-for-byte identical (lossless)"))
    print(dim(f"  processed in {dt:.1f}s"))
    return xor_stored, plain_stored, (diff_bits / elements if elements else None), zero_frac


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="local dir or HF repo id of the base model")
    ap.add_argument("--finetune", required=True, help="local dir or HF repo id of the fine-tune")
    ap.add_argument("--chunk-kb", type=int, default=64, help="average CDC chunk size in KB (default 64)")
    ap.add_argument("--zstd-level", type=int, default=3)
    ap.add_argument("--cache-dir", default=None, help="where to download HF models")
    ap.add_argument("--skip-verify", action="store_true", help="skip the lossless restore check")
    ap.add_argument("--pause", action="store_true", help="wait for Enter between levels (for recording)")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--out", default="results.json", help="write results here (default results.json)")
    args = ap.parse_args()

    base = Model(resolve(args.base, args.cache_dir), "base")
    ft = Model(resolve(args.finetune, args.cache_dir), "fine-tune")

    header("SETUP")
    print(f"  base:       {args.base}")
    print(f"              {len(base.files)} file(s), {len(base.tensors):,} tensors, {human(base.size)}")
    print(f"  fine-tune:  {args.finetune}")
    print(f"              {len(ft.files)} file(s), {len(ft.tensors):,} tensors, {human(ft.size)}")
    print(dim("\n  question: once the base is stored, how many NEW bytes does the fine-tune cost?"))
    pause(args)

    s_file = level_file(base, ft, args)
    pause(args)
    r = level_chunk(base, ft, args)
    s_chunk, n_chunks = r if r else (None, None)
    pause(args)
    s_tensor, changed, identical = level_tensor(base, ft, args)
    pause(args)
    s_xor, s_plain, bitdist, zero_frac = level_bitx(base, ft, changed, args)

    # Level 4 only covers the tensors TensorDedup couldn't remove,
    # so its total is the header plus the compressed XOR deltas.
    s_zipllm = ft.header_bytes + s_xor
    s_zstd = ft.header_bytes + s_plain
    pause(args)

    header("SUMMARY · new bytes needed to store the fine-tune (base already stored)")
    rows = [("1  File       Git LFS", s_file),
            ("2  Chunk      Xet / FastCDC", s_chunk),
            ("-  Compress   zstd per tensor (no base)", s_zstd),
            ("3  Tensor     TensorDedup", s_tensor),
            ("4  Bit        TensorDedup + BitX", s_zipllm)]
    for label, stored in rows:
        if stored is None:
            continue
        saved = pct(ft.size - stored, ft.size)
        print(f"  {label:<40} {human(stored):>12}   saved {bar(saved / 100, 24)} {saved:5.1f}%")
    print()
    print(dim("  ZipLLM paper, 3,048 repos (43 TB): file 3.2% · FastCDC 14.8% · "
              "TensorDedup 8.3% · ZipLLM 54.1%"))

    # Save the numbers so they can go into the write-up.
    results = dict(base=args.base, finetune=args.finetune,
                   base_bytes=base.size, finetune_bytes=ft.size,
                   tensors=len(ft.tensors), identical_tensors=len(identical),
                   chunks=n_chunks, chunk_kb=args.chunk_kb,
                   stored=dict(file=s_file, chunk=s_chunk, zstd=s_zstd,
                               tensor=s_tensor, tensor_bitx=s_zipllm),
                   bit_distance=bitdist, xor_zero_fraction=zero_frac)
    with open(args.out, "w") as fh:
        json.dump(results, fh, indent=2)
    print(dim(f"\n  results written to {args.out}"))


if __name__ == "__main__":
    main()
