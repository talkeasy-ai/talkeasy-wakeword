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
from pathlib import Path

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
    print(f"{len(paths)} audio files to process")

    F = AudioFeatures(inference_framework=args.inference_framework, ncpu=args.ncpu)

    # Estimate output shape with a probe batch (first batch, then rescale)
    gen = iter_clip_batches(paths, clip_size=args.clip_size, batch_clips=args.batch_clips,
                            max_clips=args.max_clips)
    first_batch = next(gen, None)
    if first_batch is None:
        raise SystemExit("No audio clips were produced! Check the input paths.")

    probe = F.embed_clips(first_batch, batch_size=min(64, first_batch.shape[0]), ncpu=args.ncpu)
    n_frames, dim = probe.shape[1], probe.shape[2]

    # memmap output: N grows in chunks; exact N unknown upfront, so write in blocks
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    n_written = 0
    block = 4096
    fp = np.lib.format.open_memmap(args.output, mode="w+", dtype=np.float32,
                                   shape=(block, n_frames, dim))

    def write_batch(feats):
        nonlocal fp, n_written
        while n_written + feats.shape[0] > fp.shape[0]:
            # grow the memmap by another block
            new_shape = (fp.shape[0] + block, n_frames, dim)
            fp.flush()
            new_fp = np.lib.format.open_memmap(args.output, mode="r+", dtype=np.float32,
                                               shape=new_shape)
            new_fp[:fp.shape[0]] = fp
            fp = new_fp
        fp[n_written:n_written + feats.shape[0]] = feats
        n_written += feats.shape[0]
        fp.flush()

    write_batch(probe)
    for i, batch in enumerate(iter_clip_batches(paths, clip_size=args.clip_size,
                                                batch_clips=args.batch_clips,
                                                max_clips=args.max_clips)):
        if i == 0:  # first batch was already processed as the probe
            continue
        feats = F.embed_clips(batch, batch_size=min(64, batch.shape[0]), ncpu=args.ncpu)
        write_batch(feats)
        if i % 25 == 0:
            print(f"  {n_written} clips embedded")

    fp.flush()
    del fp
    print(f"Wrote {n_written} clips. Trimming the memmap to the exact size...")
    if n_written > 0:
        trim_mmap(args.output)
    else:
        os.remove(args.output)
        raise SystemExit("No clips were written.")
    print(f"Done: {args.output}")


if __name__ == "__main__":
    main()
