#!/usr/bin/env python
"""
Build a pronunciation dictionary for any espeak-ng language.

The dictionary ({word: "tok1 tok2 ..."}) is used by
`openwakeword.data.generate_adversarial_texts(..., language=...)` to create
phoneme-overlap adversarial negatives for wake word training.

Word sources:
  1. A plain text file, one word per line (--word-list)
  2. Common Voice sentences via the HF `datasets` streaming API (--from-common-voice),
     which downloads only metadata shards, not the audio clips.

Examples:
  # From a word list
  python cloud/swahili/build_pronunciation_dict.py --word-list words.txt \
      --output-dict cloud/swahili/data/sw_pronunciation_dict.json

  # From Common Voice Swahili sentences (metadata only)
  python cloud/swahili/build_pronunciation_dict.py --from-common-voice \
      --output-dict cloud/swahili/data/sw_pronunciation_dict.json \
      --save-word-list cloud/swahili/data/sw_words.txt
"""
import argparse
import re
import sys
from pathlib import Path

# Make the `openwakeword` package importable when this script is run from anywhere
# (repo root, subprocess, Colab), not just from the repository root directory.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))


def get_words_from_common_voice(dataset_id, language, min_frequency=1, max_sentences=None):
    """
    Extract unique words from Common Voice sentences (streaming, no audio download).
    """
    from datasets import load_dataset

    word_counts = {}
    n_sentences = 0
    for split in ["train", "validation"]:
        try:
            ds = load_dataset(dataset_id, language, split=split, streaming=True)
        except Exception as e:
            print(f"Warning: could not load split '{split}': {e}")
            continue

        for i, sample in enumerate(ds):
            sentence = sample.get("sentence", "") or ""
            for w in re.findall(r"[A-Za-z]+", sentence.lower()):
                word_counts[w] = word_counts.get(w, 0) + 1
            n_sentences += 1
            if i % 50000 == 0 and i:
                print(f"  {split}: {i} sentences, {len(word_counts)} unique words so far")
            if max_sentences and i + 1 >= max_sentences:
                break

    print(f"Total sentences processed: {n_sentences}")
    return sorted(w for w, c in word_counts.items() if c >= min_frequency)


def get_words_from_fleurs(config, min_frequency=1):
    """
    Extract unique words from FLEURS transcriptions (all splits).
    """
    from datasets import load_dataset

    word_counts = {}
    for split in ["train", "validation", "test"]:
        ds = load_dataset("google/fleurs", config, split=split)
        for sample in ds:
            for w in re.findall(r"[A-Za-z]+", sample["transcription"].lower()):
                word_counts[w] = word_counts.get(w, 0) + 1
        print(f"  {split}: {len(ds)} sentences, {len(word_counts)} unique words so far")

    return sorted(w for w, c in word_counts.items() if c >= min_frequency)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--language", default="sw", help="espeak-ng language code (default: sw)")
    parser.add_argument("--word-list", help="text file with one word per line")
    parser.add_argument("--from-common-voice", action="store_true",
                        help="extract words from Common Voice sentences (streaming metadata only)")
    parser.add_argument("--from-fleurs", action="store_true",
                        help="extract words from FLEURS transcriptions (HF datasets)")
    parser.add_argument("--fleurs-config", default="sw_ke",
                        help="FLEURS language config (default: %(default)s)")
    parser.add_argument("--dataset-id", default="mozilla-foundation/common_voice_17_0",
                        help="HF dataset id for Common Voice (default: %(default)s)")
    parser.add_argument("--min-frequency", type=int, default=1,
                        help="minimum occurrence count for a word to be included (default: 1)")
    parser.add_argument("--max-sentences", type=int, default=None,
                        help="cap on sentences per split, for smoke tests")
    parser.add_argument("--save-word-list", help="optionally save the extracted word list")
    parser.add_argument("--output-dict", required=True, help="output pronunciation dictionary JSON")
    args = parser.parse_args()

    if args.word_list:
        words = [line.strip() for line in open(args.word_list, encoding="utf-8") if line.strip()]
        print(f"Loaded {len(words)} words from {args.word_list}")
    elif args.from_common_voice:
        print(f"Extracting words from {args.dataset_id} ({args.language})...")
        words = get_words_from_common_voice(
            args.dataset_id, args.language,
            min_frequency=args.min_frequency, max_sentences=args.max_sentences
        )
        print(f"{len(words)} unique words")
    elif args.from_fleurs:
        words = get_words_from_fleurs(args.fleurs_config, min_frequency=args.min_frequency)
        print(f"{len(words)} unique words")
    else:
        parser.error("Provide --word-list, --from-common-voice, or --from-fleurs")

    if args.save_word_list:
        Path(args.save_word_list).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save_word_list).write_text("\n".join(words), encoding="utf-8")
        print(f"Saved word list to {args.save_word_list}")

    from openwakeword.data import build_pronunciation_dict

    Path(args.output_dict).parent.mkdir(parents=True, exist_ok=True)
    word_phone_dict = build_pronunciation_dict(words, args.language, args.output_dict)
    print(f"Wrote {len(word_phone_dict)} entries to {args.output_dict}")


if __name__ == "__main__":
    main()
