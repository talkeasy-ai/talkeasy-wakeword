#!/usr/bin/env python
"""
Build a license-clean negative embedding bundle for wake word training.

Replaces the upstream default (`davidscripka/openwakeword_features`, which is
CC-BY-NC-SA and therefore unusable commercially). Input audio comes from
license-clean sources: Common Voice (CC0), FLEURS (CC-BY), ALFFA (MIT),
MUSAN (CC-BY), FMA subset (CC-BY).

The output is a memmapped .npy of openWakeWord speech embeddings
(float32, shape (N, frames, 96)), computed with the frozen feature extractors,
suitable as general negatives in `mmap_batch_generator` and as the false
positive validation set.

Examples:
  # From a directory of audio files
  python cloud/swahili/build_negative_embeddings.py --audio-dir /data/sw/negatives \
      --output cloud/swahili/data/negative_features.npy --max-clips 50000

  # From a manifest tsv (first column = file path)
  python cloud/swahili/build_negative_embeddings.py --manifest files.tsv \
      --output /tmp/neg.npy --max-clips 2000
"""
import argparse
import os
import sys
from pathlib import Path

# Make the `openwakeword` package importable when this script is run from anywhere
# (repo root, subprocess, Colab), not just from the repository root directory.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np

from openwakeword import torchaudio_compat  # noqa: F401 (patches torchaudio.load for torchaudio>=2.9)


def iter_clip_batches(file_paths, clip_size=32000, batch_clips=64, max_clips=None, sr_target=16000):
    """
    Yield batches of fixed-length (clip_size) 16-bit PCM mono clips from a list of audio files.
    Files are resampled to sr_target when needed; leftovers are carried across files.
    """
    import torchaudio

    buffer = []
    remainder = np.empty(0, dtype=np.float32)
    total = 0

    for path in file_paths:
        if total >= (max_clips or float("inf")):
            break
        try:
            waveform, sr = torchaudio.load(path)
        except Exception:
            continue
        if waveform.numel() == 0:
            continue

        if sr != sr_target:
            waveform = torchaudio.functional.resample(waveform, sr, sr_target)
        x = np.asarray(waveform, dtype=np.float32)
        if x.ndim > 1:  # take first channel
            x = x[0]

        x = np.concatenate([remainder, x])
        while x.shape[0] >= clip_size:
            chunk = x[:clip_size]
            buffer.append(np.clip(chunk * 32767, -32768, 32767).astype(np.int16))
            x = x[clip_size:]
            total += 1
            if len(buffer) >= batch_clips:
                yield np.vstack(buffer)
                buffer = []
            if max_clips and total >= max_clips:
                break
        remainder = x

    if buffer:
        yield np.vstack(buffer)


def collect_paths(args):
    if args.manifest:
        paths = []
        for line in open(args.manifest, encoding="utf-8"):
            line = line.strip()
            if line and not line.startswith("#"):
                paths.append(line.split("\t")[0])
        return paths
    elif args.audio_dir:
        exts = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
        paths = [str(p) for p in sorted(Path(args.audio_dir).rglob("*"))
                 if p.suffix.lower() in exts]
        return paths
    else:
        raise SystemExit("Provide --audio-dir or --manifest")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--audio-dir", help="directory of audio files to embed")
    parser.add_argument("--manifest", help="tsv/csv manifest, first column = audio file path")
    parser.add_argument("--output", required=True, help="output .npy (memmapped float32)")
    parser.add_argument("--clip-size", type=int, default=32000, help="samples per clip (default: 32000 = 2 s)")
    parser.add_argument("--batch-clips", type=int, default=64, help="clips per feature batch (default: 64)")
    parser.add_argument("--max-clips", type=int, default=None, help="stop after this many clips")
    parser.add_argument("--ncpu", type=int, default=1, help="threads for feature extraction (default: 1)")
    parser.add_argument("--inference-framework", default="tflite", choices=["tflite", "onnx"])
    args = parser.parse_args()

    from openwakeword.data import trim_mmap
    from openwakeword.utils import AudioFeatures

    paths = collect_paths(args)
    print(f"{len(paths)} audio files to process", flush=True)

    # Pre-scan file durations to size the output memmap exactly (no dynamic growth;
    # growing a memmap on macOS is unreliable and hangs)
    import soundfile as sf
    total_samples = 0
    scanned = 0
    for p in paths:
        try:
            total_samples += sf.info(p).frames
        except Exception:
            continue
        scanned += 1
        if args.max_clips and total_samples // args.clip_size >= args.max_clips:
            break
    n_est = total_samples // args.clip_size + args.batch_clips + 2  # slack for edge effects
    if args.max_clips:
        n_est = min(n_est, args.max_clips)
    print(f"~{total_samples/16000/3600:.2f} h of audio ({scanned} files) -> up to {n_est} clips", flush=True)

    F = AudioFeatures(inference_framework=args.inference_framework, ncpu=args.ncpu)

    # Single pass: probe the shape on the first batch, then create the memmap and fill it
    fp = None
    n_frames = dim = None
    row = 0
    for batch in iter_clip_batches(paths, clip_size=args.clip_size, batch_clips=args.batch_clips,
                                   max_clips=args.max_clips):
        feats = F.embed_clips(batch, batch_size=min(64, batch.shape[0]), ncpu=args.ncpu)
        if fp is None:
            n_frames, dim = feats.shape[1], feats.shape[2]
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            fp = np.lib.format.open_memmap(args.output, mode="w+", dtype=np.float32,
                                           shape=(n_est, n_frames, dim))

        n_write = min(feats.shape[0], n_est - row)
        if n_write <= 0:
            break
        fp[row:row + n_write] = feats[:n_write]
        row += n_write
        if row % 1024 < args.batch_clips:
            print(f"  {row} clips embedded", flush=True)
        if row >= n_est:
            break

    if fp is None or row == 0:
        raise SystemExit("No audio clips were produced! Check the input paths.")

    fp.flush()
    del fp
    print(f"Wrote {row} clips. Trimming the memmap to the exact size...", flush=True)
    trim_mmap(args.output)
    print(f"Done: {args.output}", flush=True)


if __name__ == "__main__":
    main()
