"""Pack or unpack StrictPara_EN_Mega/train.jsonl as <40MB gzip shards with SHA-256 verification."""

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
TRAIN_PATH = BASE_DIR / "train.jsonl"
SHARD_DIR = BASE_DIR / "train_shards"
MANIFEST_PATH = SHARD_DIR / "manifest.json"
MAX_SHARD_BYTES = 40 * 1024 * 1024  # 40 MiB per chunk (under GitHub 50MB warning / 100MB limit)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def pack() -> None:
    if not TRAIN_PATH.exists():
        raise FileNotFoundError(f"Missing {TRAIN_PATH}")
    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    for old in SHARD_DIR.glob("train.jsonl.gz.part*"):
        old.unlink()

    orig_hash = hashlib.sha256()
    orig_bytes = 0
    line_count = 0

    buf = io.BytesIO()
    with TRAIN_PATH.open("rb") as fin, gzip.GzipFile(fileobj=buf, mode="wb", compresslevel=6, mtime=0) as gz:
        while chunk := fin.read(4 * 1024 * 1024):
            orig_hash.update(chunk)
            orig_bytes += len(chunk)
            line_count += chunk.count(b"\n")
            gz.write(chunk)

    gz_bytes = buf.getvalue()
    parts = []
    for idx in range(0, len(gz_bytes), MAX_SHARD_BYTES):
        slice_bytes = gz_bytes[idx : idx + MAX_SHARD_BYTES]
        part_name = f"train.jsonl.gz.part{idx // MAX_SHARD_BYTES:02d}"
        part_path = SHARD_DIR / part_name
        part_path.write_bytes(slice_bytes)
        parts.append(
            {
                "name": part_name,
                "bytes": len(slice_bytes),
                "sha256": hashlib.sha256(slice_bytes).hexdigest(),
            }
        )

    manifest = {
        "target": "train.jsonl",
        "original_bytes": orig_bytes,
        "original_lines": line_count,
        "original_sha256": orig_hash.hexdigest(),
        "gzip_bytes": len(gz_bytes),
        "parts": parts,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Packed {orig_bytes / 1e6:.2f} MB ({line_count} lines) -> {len(parts)} parts ({len(gz_bytes) / 1e6:.2f} MB total)")


def unpack(force: bool = False) -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if TRAIN_PATH.exists() and not force:
        existing_hash = sha256_file(TRAIN_PATH)
        if existing_hash == manifest["original_sha256"]:
            print(f"Verified existing {TRAIN_PATH.name} matches SHA-256 ({existing_hash[:12]}...)")
            return
        raise RuntimeError(f"Existing {TRAIN_PATH.name} hash mismatch; rerun with --force to overwrite.")

    gz_chunks = []
    for part in manifest["parts"]:
        part_path = SHARD_DIR / part["name"]
        data = part_path.read_bytes()
        actual = hashlib.sha256(data).hexdigest()
        if actual != part["sha256"]:
            raise RuntimeError(f"Corrupted shard {part['name']}: expected {part['sha256']}, got {actual}")
        gz_chunks.append(data)

    gz_stream = io.BytesIO(b"".join(gz_chunks))
    out_hash = hashlib.sha256()
    out_bytes = 0
    with gzip.GzipFile(fileobj=gz_stream, mode="rb") as gz, TRAIN_PATH.open("wb") as fout:
        while chunk := gz.read(4 * 1024 * 1024):
            fout.write(chunk)
            out_hash.update(chunk)
            out_bytes += len(chunk)

    if out_hash.hexdigest() != manifest["original_sha256"] or out_bytes != manifest["original_bytes"]:
        raise RuntimeError("Decompressed SHA-256 or size mismatch!")
    print(f"Restored {TRAIN_PATH.name}: {out_bytes / 1e6:.2f} MB, SHA-256={out_hash.hexdigest()[:12]}...")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", action="store_true", help="Compress train.jsonl into verified <40MB shards")
    parser.add_argument("--force", action="store_true", help="Overwrite train.jsonl if present during unpack")
    args = parser.parse_args()
    if args.pack:
        pack()
    else:
        unpack(force=args.force)
