# Copyright 2022 David Scripka. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json

import numpy as np
import pytest

from openwakeword.data import (
    _find_espeak_binary,
    build_pronunciation_dict,
    generate_adversarial_texts,
    load_pronunciation_dict,
    phonemize_espeak,
    phonemize_espeak_batch,
)


def espeak_available():
    try:
        _find_espeak_binary()
        return True
    except RuntimeError:
        return False


pytestmark = pytest.mark.skipif(
    not espeak_available(), reason="espeak-ng binary not available (install espeak-ng or set ESPEAK_NG_PATH)"
)

SWAHILI_WORDS = [
    "habari", "asubuhi", "karibu", "rafiki", "swahili", "tafadhali", "sana", "nyumba",
    "chakula", "maji", "mtoto", "barabara", "shule", "kazi", "zuri", "nzuri", "safari",
    "gari", "sokoni", "duka", "mwalimu", "kitabu", "meza", "mlango", "dirisha", "jua",
    "mvua", "mto", "bahari", "mji", "kijiji", "ndoto", "furaha", "amka", "kuamka",
    "saa", "ya", "upendo", "familia", "chuo", "wiki", "mwezi", "mwaka", "leo", "kesho",
]

STRESS_MARKERS = ("\u02c8", "\u02cc")


def strip_markers(tokens):
    return [t.lstrip("\u02c8\u02cc") for t in tokens if t not in ("\u02c8", "\u02cc")]


def test_phonemize_espeak_swahili():
    phones = phonemize_espeak("habari ya asubuhi", "sw")
    assert len(phones) == 3
    assert strip_markers(phones[0]) == ["h", "a", "b", "a", "r", "i"]
    assert strip_markers(phones[1]) == ["j", "a"]


def test_phonemize_espeak_batch_alignment():
    words = ["habari", "asubuhi", "amka", "kuamka", "tafadhali"]
    phones_batch = phonemize_espeak_batch(words, "sw")
    assert len(phones_batch) == len(words)
    for word, tokens in zip(words, phones_batch):
        single = phonemize_espeak(word, "sw")
        assert len(single) == 1
        assert strip_markers(tokens) == strip_markers(single[0])


def test_build_and_load_pronunciation_dict(tmp_path):
    output_path = str(tmp_path / "dict.json")
    word_phone_dict = build_pronunciation_dict(SWAHILI_WORDS, "sw", output_path)
    assert len(word_phone_dict) == len(SWAHILI_WORDS)
    assert word_phone_dict["habari"] == "h a b a r i"

    loaded = load_pronunciation_dict(output_path)
    assert loaded == word_phone_dict

    # Resumability: no re-phonemization of existing words, still correct
    merged = build_pronunciation_dict(SWAHILI_WORDS + ["wakati"], "sw", output_path)
    assert len(merged) == len(SWAHILI_WORDS) + 1


def test_generate_adversarial_texts_espeak(tmp_path):
    output_path = str(tmp_path / "dict.json")
    build_pronunciation_dict(SWAHILI_WORDS, "sw", output_path)

    # seed sampling for reproducibility
    np.random.seed(0)
    adv = generate_adversarial_texts(
        "habari ya asubuhi", 20, include_partial_phrase=0.5, include_input_words=0.3,
        language="sw", pronunciation_dict_path=output_path
    )
    assert isinstance(adv, list)
    assert len(adv) > 0
    assert "habari ya asubuhi" not in adv

    # every word in every phrase should come from the vocabulary
    for phrase in adv:
        for word in phrase.split():
            assert word in SWAHILI_WORDS


def test_generate_adversarial_texts_requires_dict():
    with pytest.raises(ValueError, match="pronunciation_dict_path"):
        generate_adversarial_texts("habari", 5, language="sw")
