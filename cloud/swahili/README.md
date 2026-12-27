# Swahili — M1 dataset pipeline (cloud side)

License-clean datasets and artifacts for training the Swahili base wake word model.
Per the design doc at `/Users/nati/.opencode/plan/talkeasy-low-resource-wakeword-design.md`.

## Status

- [x] espeak-ng phonemizer wired into `openwakeword/data.py`
      (`phonemize_espeak`, `phonemize_espeak_batch`, `build_pronunciation_dict`,
      `generate_adversarial_texts(..., language=...)`) + regression tests in `tests/test_data_espeak.py`
- [x] vendored `piper-phonemize` aarch64 CLI at `vendor/piper-phonemize/` (fallback phonemizer; gitignored)
- [x] Swahili pronunciation dictionary: 72,779 entries (ALFFA vocab+transcripts, MIT; + FLEURS words, CC-BY)
      at `cloud/swahili/data/sw_pronunciation_dict.json` (gitignored artifact)
- [x] Adversarial phrase generation verified at scale (e.g. "saa ya kuamka" → "staa fwa kukaba", ...)
- [x] License-clean negative embedding bundle script (`build_negative_embeddings.py`);
      smoke-tested on FLEURS `sw_ke` (300 clips → (300, 16, 96) float32)
- [ ] Full negative bundle runs: FLEURS (running), then MUSAN / FMA / Common Voice audio
- [ ] Wire bundles into `mmap_batch_generator` for M2 base-model training

## Fixed upstream bugs on the way

- `utils.py`: `embed_clips`/`AudioFeatures` crashed in tflite mode (`onnx_execution_provider`
  never set). Now falls back to serial per-row inference when no thread pool is available.
- `data.py`: `_convert_clip` used `os.system` (shell-injection risk) — now `subprocess.call`.

## Scripts

### `build_pronunciation_dict.py`

Builds `{word: "tok1 tok2 ..."}` JSON used for phoneme-overlap adversarial negatives.

```bash
# metadata-only word extraction from Common Voice (no audio download)
python cloud/swahili/build_pronunciation_dict.py --from-common-voice \
    --output-dict cloud/swahili/data/sw_pronunciation_dict.json \
    --save-word-list cloud/swahili/data/sw_words.txt

# quick smoke test
python cloud/swahili/build_pronunciation_dict.py --from-common-voice --max-sentences 20000 \
    --output-dict /tmp/sw_dict_smoke.json
```

## Data sources (all commercial-OK)

| Source | License | Role |
|---|---|---|
| Common Voice Swahili (`cv-corpus-28.0`) | CC0-1.0 | negatives, cross-speaker impostors, word list |
| FLEURS `swa_sw` | CC-BY-4.0 | additional negatives |
| ALFFA Swahili (OpenSLR 25) | MIT | additional negatives |
| MUSAN (OpenSLR 17) | CC-BY-4.0 (per-file) | noise/music mixing |
| FMA subset | CC-BY-4.0 | background music |
| MIT IR Survey | CC-BY-4.0 | RIR reverb |

**Rejected:** `davidscripka/openwakeword_features` (ACAV100M, CC-BY-NC-SA) — non-commercial.

## Notes

- espeak-ng binary resolution order: `ESPEAK_NG_PATH` env → `PATH` → `/opt/homebrew/bin` → `/usr/local/bin` → vendored `vendor/piper-phonemize/bin/espeak-ng`.
- The pronunciation dictionary artifact is gitignored (`data/`) — regenerate with the script; it needs espeak-ng installed.
