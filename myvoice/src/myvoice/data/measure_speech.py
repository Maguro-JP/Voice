"""Objective speech measurements. Runs inside the engine environment, not in MyVoice.

Usage: python measure_speech.py REQUEST.json RESULT.json

The request names real recordings of the speaker and the clips to measure. Each clip gets
``similarity`` (cosine between speaker embeddings, against the mean of the real
recordings; a real recording is compared with the others) and ``cer`` (character error
rate of a speech recognizer against the intended text).
"""
import json
import math
import re
import sys
import unicodedata

import soundfile
import torch
import torchaudio
from transformers import (AutoFeatureExtractor, WavLMForXVector, WhisperForConditionalGeneration,
                          WhisperProcessor)

RATE = 16000


def load(path):
    data, rate = soundfile.read(path, dtype="float32", always_2d=True)
    return torchaudio.functional.resample(torch.from_numpy(data.mean(axis=1)), rate, RATE)


def normalize(text):
    text = re.sub(r"\[[^\]]*\]|<[^>]*>", "", text)  # Delivery tags are not spoken.
    return "".join(c for c in unicodedata.normalize("NFKC", text).lower()
                   if unicodedata.category(c)[0] in "LN")


def character_error_rate(expected, heard):
    expected, heard = normalize(expected), normalize(heard)
    row = list(range(len(heard) + 1))
    for i, a in enumerate(expected, 1):
        previous, row[0] = row[0], i
        for j, b in enumerate(heard, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (a != b))
    return row[-1] / max(1, len(expected))


def pieces(wave):
    """Cut a clip into parts of at most 30 seconds, which is what Whisper hears at a time.

    The parts are about equal and each cut sits at the quietest moment nearby. A short
    remainder would be "recognized" as a sentence nobody said, and a cut inside a word
    costs characters on both sides.
    """
    if len(wave) <= 30 * RATE:
        return [wave]
    count, reach, step = math.ceil(len(wave) / (25 * RATE)), int(2.5 * RATE), RATE // 10
    cuts = []
    for k in range(1, count):
        start = len(wave) * k // count - reach
        loudness = wave[start:start + 2 * reach].unfold(0, step, step).square().mean(1)
        cuts.append(start + int(loudness.argmin()) * step + step // 2)
    return wave.tensor_split(cuts)


@torch.inference_mode()
def main(request_path, result_path):
    with open(request_path, encoding="utf-8") as stream:
        request = json.load(stream)
    audio = {path: load(path) for path in
             dict.fromkeys(request["real"] + [clip["path"] for clip in request["clips"]])}

    name, revision = request["speaker_model"]
    extractor = AutoFeatureExtractor.from_pretrained(name, revision=revision)
    speaker_model = WavLMForXVector.from_pretrained(name, revision=revision).eval()
    embeddings = {}
    for path, wave in audio.items():
        inputs = extractor(wave.numpy(), sampling_rate=RATE, return_tensors="pt")
        embeddings[path] = torch.nn.functional.normalize(speaker_model(**inputs).embeddings[0], dim=0)
    del speaker_model

    name, revision = request["speech_model"]
    processor = WhisperProcessor.from_pretrained(name, revision=revision)
    recognizer = WhisperForConditionalGeneration.from_pretrained(name, revision=revision).eval()
    results = []
    for clip in request["clips"]:
        others = [embeddings[path] for path in request["real"] if path != clip["path"]]
        similarity = float(torch.cosine_similarity(embeddings[clip["path"]], torch.stack(others).mean(0), dim=0))
        heard = ""
        for piece in pieces(audio[clip["path"]]):
            features = processor(piece.numpy(), sampling_rate=RATE, return_tensors="pt").input_features
            tokens = recognizer.generate(features, language="ja", task="transcribe")
            heard += processor.batch_decode(tokens, skip_special_tokens=True)[0]
        results.append({"similarity": similarity, "cer": character_error_rate(clip["text"], heard)})
    with open(result_path, "w", encoding="utf-8") as stream:
        json.dump(results, stream)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
