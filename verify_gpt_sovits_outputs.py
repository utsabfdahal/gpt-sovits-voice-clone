"""Measure output integrity, intelligibility, and speaker similarity."""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf


ROOT = Path(__file__).resolve().parent
REPO = ROOT / "GPT-SoVITS"
COMPARISON = ROOT / "dataset" / "comparison"
PATHS = {
    "reference": ROOT / "dataset/reference/reference.wav",
    "original": COMPARISON / "original.wav",
    "zero_shot": COMPARISON / "zero_shot.wav",
    "fine_tuned": COMPARISON / "fine_tuned.wav",
}


def audio_stats(path: Path) -> dict[str, float | int]:
    audio, sample_rate = sf.read(path, always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return {
        "sample_rate": int(sample_rate),
        "duration_seconds": round(len(audio) / sample_rate, 3),
        "peak_dbfs": round(float(20 * np.log10(np.max(np.abs(audio)) + 1e-9)), 2),
        "rms_dbfs": round(float(20 * np.log10(np.sqrt(np.mean(audio * audio)) + 1e-9)), 2),
        "clipped_samples": int(np.count_nonzero(np.abs(audio) >= 0.9999)),
    }


def normalize_words(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9' ]+", " ", text.lower()).split()


def word_error_rate(expected: str, actual: str) -> float:
    target = normalize_words(expected)
    result = normalize_words(actual)
    previous = list(range(len(result) + 1))
    for row, target_word in enumerate(target, 1):
        current = [row]
        for column, result_word in enumerate(result, 1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[column] + 1,
                    previous[column - 1] + (target_word != result_word),
                )
            )
        previous = current
    return previous[-1] / max(len(target), 1)


def speaker_similarities(paths: dict[str, Path]) -> dict[str, float]:
    import torch
    import torchaudio
    import torch.nn.functional as functional

    os.chdir(REPO)
    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(REPO / "GPT_SoVITS"))
    from GPT_SoVITS.sv import SV
    import kaldi as Kaldi

    model = SV("cpu", False)
    embeddings = {}
    for name, path in paths.items():
        audio, sample_rate = torchaudio.load(str(path))
        audio = audio.mean(dim=0, keepdim=True)
        if sample_rate != 16000:
            audio = torchaudio.functional.resample(audio, sample_rate, 16000)
        with torch.no_grad():
            features = torch.stack(
                [Kaldi.fbank(item.unsqueeze(0), num_mel_bins=80, sample_frequency=16000, dither=0) for item in audio]
            )
            embedding = model.embedding_model(features)
        embeddings[name] = functional.normalize(embedding.float().flatten(), dim=0)

    def cosine(first: str, second: str) -> float:
        return round(float(torch.dot(embeddings[first], embeddings[second]).item()), 4)

    result = {
        "reference_vs_original": cosine("reference", "original"),
        "zero_shot_vs_original": cosine("zero_shot", "original"),
        "fine_tuned_vs_original": cosine("fine_tuned", "original"),
        "zero_shot_vs_reference": cosine("zero_shot", "reference"),
        "fine_tuned_vs_reference": cosine("fine_tuned", "reference"),
    }
    result["fine_tuning_delta_vs_original"] = round(
        result["fine_tuned_vs_original"] - result["zero_shot_vs_original"], 4
    )
    return result


def transcriptions(paths: dict[str, Path], target: str) -> dict[str, dict[str, str | float]]:
    from faster_whisper import WhisperModel

    model = WhisperModel("base.en", device="cpu", compute_type="int8")
    output = {}
    for name, path in paths.items():
        segments, _ = model.transcribe(str(path), language="en", beam_size=5)
        text = " ".join(segment.text.strip() for segment in segments).strip()
        output[name] = {"text": text, "wer": round(word_error_rate(target, text), 4)}
    return output


def main() -> None:
    missing = [str(path) for path in PATHS.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing comparison audio:\n" + "\n".join(missing))

    target = (COMPARISON / "target.txt").read_text(encoding="utf-8").strip()
    report = {
        "target_text": target,
        "audio": {name: audio_stats(path) for name, path in PATHS.items()},
    }
    try:
        report["speaker_similarity"] = speaker_similarities(PATHS)
    except Exception as error:
        report["speaker_similarity_error"] = repr(error)
    try:
        report["asr"] = transcriptions(
            {name: PATHS[name] for name in ("original", "zero_shot", "fine_tuned")}, target
        )
    except Exception as error:
        report["asr_error"] = repr(error)

    output = COMPARISON / "report.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("Wrote", output)


if __name__ == "__main__":
    main()