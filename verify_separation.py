"""Verify that Demucs removed background music from the speech.

Compares the original mix vs the isolated vocal stem:
  - In SRT "gap" regions (no speech) the vocal stem should be far quieter
    than the original -> proves music/background was removed.
  - In speech regions the vocal energy should be largely preserved.
Also reports the energy captured by the removed (no_vocals) stem.
"""
import os
import re
import subprocess
import wave
import numpy as np

STEM_DIR = "separated/htdemucs/bitcoin"
VOCALS = os.path.join(STEM_DIR, "vocals.wav")
NOVOX = os.path.join(STEM_DIR, "no_vocals.wav")
ORIG_MP3 = "bitcoin.mp3"
SRT_PATH = "bitcoin.srt"
FFMPEG = os.environ.get("FFMPEG_BIN", "ffmpeg")


def read_wav_mono(path):
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        n = w.getnframes()
        ch = w.getnchannels()
        raw = w.readframes(n)
    a = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        a = a.reshape(-1, ch).mean(axis=1)
    return a, sr


def ts_to_sec(ts):
    h, m, rest = ts.split(":")
    s, ms = rest.split(",")
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def parse_srt_spans(path):
    with open(path, encoding="utf-8-sig") as f:
        content = f.read()
    spans = []
    for line in content.splitlines():
        if "-->" in line:
            a, b = [p.strip() for p in line.split("-->")]
            spans.append((ts_to_sec(a), ts_to_sec(b)))
    return spans


def rms(x):
    return float(np.sqrt(np.mean(x * x))) if x.size else 0.0


def db(x):
    return 20 * np.log10(x + 1e-9)


def mask_from_spans(length, sr, spans, speech=True):
    m = np.zeros(length, dtype=bool)
    for a, b in spans:
        i, j = int(a * sr), min(int(b * sr), length)
        if j > i:
            m[i:j] = True
    return m if speech else ~m


def main():
    # decode original mp3 to mono wav at the vocal-stem samplerate for a fair compare
    voc, sr = read_wav_mono(VOCALS)
    tmp = "orig_mono_tmp.wav"
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", ORIG_MP3,
                    "-ac", "1", "-ar", str(sr), tmp], check=True)
    orig, _ = read_wav_mono(tmp)
    nov, _ = read_wav_mono(NOVOX)

    n = min(len(orig), len(voc), len(nov))
    orig, voc, nov = orig[:n], voc[:n], nov[:n]

    spans = parse_srt_spans(SRT_PATH)
    speech = mask_from_spans(n, sr, spans, speech=True)
    gaps = ~speech

    print(f"samplerate: {sr} Hz | duration: {n/sr/60:.1f} min")
    print(f"speech coverage: {speech.mean()*100:.1f}%  gaps: {gaps.mean()*100:.1f}%")
    print("-" * 56)

    og, vg = rms(orig[gaps]), rms(voc[gaps])
    os_, vs = rms(orig[speech]), rms(voc[speech])
    print("BACKGROUND (non-speech gaps):")
    print(f"  original RMS {db(og):6.1f} dB -> vocals RMS {db(vg):6.1f} dB")
    print(f"  reduction: {db(og)-db(vg):5.1f} dB   (higher = more music removed)")
    print("SPEECH regions:")
    print(f"  original RMS {db(os_):6.1f} dB -> vocals RMS {db(vs):6.1f} dB")
    print(f"  change: {db(vs)-db(os_):5.1f} dB   (near 0 = speech preserved)")
    print("-" * 56)
    print("REMOVED (no_vocals / music) stem:")
    print(f"  overall RMS {db(rms(nov)):6.1f} dB")
    print(f"  energy fraction of mix: {rms(nov)**2/(rms(orig)**2+1e-12)*100:5.1f}%")

    os.remove(tmp)


if __name__ == "__main__":
    main()
