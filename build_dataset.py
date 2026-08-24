"""Build GPT-SoVITS and LJSpeech datasets from bitcoin.mp3 + bitcoin.srt.

- Merges SRT cues into sentence-like clips capped for low-VRAM training.
- Cuts the cleaned vocal stem into 32000 Hz mono WAV files.
- Writes GPT-SoVITS .list and LJSpeech metadata formats.
- Reserves a held-out utterance for zero-shot vs fine-tuned comparison.
"""
import os
import re
import csv
import shutil
import subprocess

# --- Config -----------------------------------------------------------------
SRT_PATH = "bitcoin.srt"
# Use the Demucs-separated vocal stem (music removed) if present, else raw mp3.
AUDIO_PATH = os.environ.get("AUDIO_PATH", "separated/htdemucs/bitcoin/vocals.wav")
OUT_DIR = "dataset"
WAV_DIR = os.path.join(OUT_DIR, "wavs")
SAMPLE_RATE = 32000
PAD_START = 0.05   # seconds of lead padding
PAD_END = 0.10     # seconds of trailing padding
MIN_DUR = 1.0      # drop segments shorter than this (seconds)
MAX_DUR = 9.8      # leaves room for padding under the 10-second reference limit
FFMPEG = os.environ.get("FFMPEG_BIN", "ffmpeg")


# --- SRT parsing ------------------------------------------------------------
def ts_to_sec(ts: str) -> float:
    h, m, rest = ts.split(":")
    s, ms = rest.split(",")
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def parse_srt(path):
    with open(path, encoding="utf-8-sig") as f:
        content = f.read()
    blocks = re.split(r"\n\s*\n", content.strip())
    cues = []
    for block in blocks:
        lines = [ln for ln in block.splitlines() if ln.strip() != ""]
        if len(lines) < 2:
            continue
        # find the timing line
        timing_idx = next((i for i, ln in enumerate(lines) if "-->" in ln), None)
        if timing_idx is None:
            continue
        start_s, end_s = [p.strip() for p in lines[timing_idx].split("-->")]
        text = " ".join(lines[timing_idx + 1:]).strip()
        if not text:
            continue
        cues.append((ts_to_sec(start_s), ts_to_sec(end_s), text))
    return cues


# --- Merge cues into sentences ---------------------------------------------
SENT_END = re.compile(r'[.!?]["\')\]]?\s*$')


def merge_sentences(cues):
    segments = []
    buf_text, buf_start, buf_end = "", None, None
    for start, end, text in cues:
        if buf_start is not None and end - buf_start > MAX_DUR:
            segments.append((buf_start, buf_end, buf_text))
            buf_text, buf_start, buf_end = "", None, None
        if buf_start is None:
            buf_start = start
        buf_text = (buf_text + " " + text).strip() if buf_text else text
        buf_end = end
        if SENT_END.search(buf_text):
            segments.append((buf_start, buf_end, buf_text))
            buf_text, buf_start, buf_end = "", None, None
    if buf_text:  # trailing text with no terminal punctuation
        segments.append((buf_start, buf_end, buf_text))
    return segments


# --- Text normalization -----------------------------------------------------
def normalize_text(text):
    t = re.sub(r"\s+", " ", text).strip()
    t = t.replace("’", "'").replace("‘", "'")
    t = t.replace("“", '"').replace("”", '"')
    t = t.replace("—", "-").replace("–", "-").replace("…", "...")
    t = t.replace("|", ",")
    return t


def cut_audio(src, dst, start, dur):
    cmd = [
        FFMPEG, "-y", "-loglevel", "error",
        "-ss", f"{start:.3f}", "-t", f"{dur:.3f}",
        "-i", src,
        "-ac", "1", "-ar", str(SAMPLE_RATE),
        "-sample_fmt", "s16",
        dst,
    ]
    subprocess.run(cmd, check=True)


def choose_clip(records, excluded_ids=(), target_duration=7.0):
    candidates = [
        record for record in records
        if record[0] not in excluded_ids
        and 4.5 <= record[2] <= 9.5
        and 35 <= len(record[1]) <= 140
        and SENT_END.search(record[1])
    ]
    if not candidates:
        raise RuntimeError("No suitable 3-10 second reference clip was found")
    return min(candidates, key=lambda record: abs(record[2] - target_duration))


def main():
    os.makedirs(WAV_DIR, exist_ok=True)
    for name in os.listdir(WAV_DIR):
        if name.startswith("bitcoin_") and name.endswith(".wav"):
            os.remove(os.path.join(WAV_DIR, name))

    cues = parse_srt(SRT_PATH)
    segments = merge_sentences(cues)
    print(f"Parsed {len(cues)} cues -> {len(segments)} training segments")

    rows = []
    records = []
    kept = 0
    for i, (start, end, text) in enumerate(segments):
        seg_start = max(0.0, start - PAD_START)
        seg_end = end + PAD_END
        # avoid overlapping into the next segment
        if i + 1 < len(segments):
            seg_end = min(seg_end, segments[i + 1][0])
        dur = seg_end - seg_start
        if dur < MIN_DUR:
            continue
        kept += 1
        clip_id = f"bitcoin_{kept:04d}"
        wav_path = os.path.join(WAV_DIR, clip_id + ".wav")
        cut_audio(AUDIO_PATH, wav_path, seg_start, dur)
        norm = normalize_text(text)
        rows.append((clip_id, norm, norm))
        records.append((clip_id, norm, dur, wav_path))

    with open(os.path.join(OUT_DIR, "metadata.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="|", quoting=csv.QUOTE_NONE, escapechar="\\")
        for r in rows:
            w.writerow(r)

    reference = choose_clip(records, target_duration=7.0)
    held_out = choose_clip(records, excluded_ids={reference[0]}, target_duration=6.5)

    reference_dir = os.path.join(OUT_DIR, "reference")
    comparison_dir = os.path.join(OUT_DIR, "comparison")
    os.makedirs(reference_dir, exist_ok=True)
    os.makedirs(comparison_dir, exist_ok=True)
    shutil.copy2(reference[3], os.path.join(reference_dir, "reference.wav"))
    shutil.copy2(held_out[3], os.path.join(comparison_dir, "original.wav"))
    with open(os.path.join(reference_dir, "reference.txt"), "w", encoding="utf-8") as f:
        f.write(reference[1] + "\n")
    with open(os.path.join(comparison_dir, "target.txt"), "w", encoding="utf-8") as f:
        f.write(held_out[1] + "\n")

    with open(os.path.join(OUT_DIR, "gpt_sovits.list"), "w", encoding="utf-8", newline="\n") as f:
        for clip_id, text, _, wav_path in records:
            if clip_id == held_out[0]:
                continue
            absolute_wav = os.path.abspath(wav_path).replace("\\", "/")
            f.write(f"{absolute_wav}|my_voice|en|{text}\n")

    total = len(rows)
    print(f"Wrote {total} clips to {WAV_DIR}")
    print(f"Wrote metadata: {os.path.join(OUT_DIR, 'metadata.csv')}")
    print(f"Wrote GPT-SoVITS manifest: {os.path.join(OUT_DIR, 'gpt_sovits.list')}")
    print(f"Reference: {reference[0]} ({reference[2]:.2f}s) - {reference[1]}")
    print(f"Held out: {held_out[0]} ({held_out[2]:.2f}s) - {held_out[1]}")


if __name__ == "__main__":
    main()
