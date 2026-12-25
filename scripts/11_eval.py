"""Measurement-only evaluation harness: renders a fixed test video through the real,
unmodified pipeline and writes a metrics report + per-segment CSV, so pipeline changes
can be judged against numbers instead of just listening.

This script does not change pipeline_lib.py or alter any rendering behavior -- the
transcribe/translate/synthesize calls below are the exact same calls the app itself
makes. The only place this script reaches into pipeline_lib's private functions
(_fit_duration, _place_segments_on_timeline, MAX_TIMELINE_COMPRESSION) is in
compute_segment_metrics(), and only *after* the real render has already finished and its
output has been saved -- that's a separate, read-only replay against the cached,
immutable per-segment audio, purely to attribute duration-error/compression numbers to
individual segments. It reuses the real _fit_duration (so the compression math is
byte-for-byte what production does) inside a small hand-copy of
_place_segments_on_timeline's cursor/lookahead loop (needed for per-segment attribution,
since the pipeline's own version doesn't report which segment triggered which
compression) -- keep that loop in sync by hand if _place_segments_on_timeline changes.

Metrics:
  Per segment: duration error (final synthesized length vs. the source segment's
    end-start), how much time-compression was applied, whether it hit
    MAX_TIMELINE_COMPRESSION's clamp.
  Whole render: integrated LUFS and true peak (dBTP) of the final mix, and a
    round-trip WER -- re-transcribe the rendered audio with faster-whisper and compare
    against a single whole-transcript translation of the source (translated once, as a
    unit, independent of the per-sentence translations actually spoken -- this is a
    fresh reference, not a repeat of what was already synthesized).

Usage:
    python scripts/11_eval.py [video_path] [--target-lang pt] [--draft] [--with-background]
"""

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import soundfile as sf

import pipeline_lib as pl

ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIR = ROOT / "source"
EVAL_DIR = ROOT / "output" / "eval"

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".webm", ".avi"}


def find_source_video() -> Path:
    candidates = sorted(p for p in SOURCE_DIR.iterdir() if p.suffix.lower() in VIDEO_EXTENSIONS)
    if not candidates:
        raise FileNotFoundError(f"No video file found in {SOURCE_DIR}")
    return candidates[0]


def compute_segment_metrics(placed: list[tuple], sample_rate: int) -> list[dict]:
    """placed: ordered list of (start, end, raw_wav) per segment -- raw_wav is the
    cached, uncompressed per-segment audio from output/cache_multivoice/. Mirrors
    pipeline_lib.py's _place_segments_on_timeline cursor/lookahead logic (see module
    docstring) to attribute duration-error and compression metrics to each segment,
    reusing the real _fit_duration for the actual compression math."""
    starts = [p[0] for p in placed]
    cursor = 0.0
    max_rate = 1.0 / (1.0 - pl.MAX_TIMELINE_COMPRESSION)
    rows = []

    for i, (start, end, wav) in enumerate(placed):
        target_start = start if (start is not None and start > cursor) else cursor
        natural_seconds = len(wav) / sample_rate

        next_start = next((s for s in starts[i + 1 :] if s is not None and s > target_start), None)
        available = (next_start - target_start) if next_start is not None else None

        final_wav = wav
        requested_rate = 1.0
        applied_rate = 1.0
        hit_clamp = False
        if available is not None and natural_seconds > available:
            requested_rate = natural_seconds / available if available > 0 else float("inf")
            hit_clamp = requested_rate > max_rate + 1e-9
            final_wav = pl._fit_duration(wav, sample_rate, available)
            applied_rate = natural_seconds / (len(final_wav) / sample_rate)

        final_seconds = len(final_wav) / sample_rate
        source_duration = (end - start) if (start is not None and end is not None) else None
        duration_error = (final_seconds - source_duration) if source_duration is not None else None

        rows.append(
            {
                "index": i,
                "start": start,
                "end": end,
                "source_duration_seconds": source_duration,
                "natural_seconds": natural_seconds,
                "final_seconds": final_seconds,
                "duration_error_seconds": duration_error,
                "requested_compression_rate": requested_rate,
                "applied_compression_rate": applied_rate,
                "hit_max_compression_clamp": hit_clamp,
            }
        )
        cursor = target_start + final_seconds

    return rows


def true_peak_dbtp(wav: np.ndarray, sample_rate: int, oversample: int = 4) -> float:
    """Approximates ITU-R BS.1770 true peak via 4x oversampling (the standard's
    recommended minimum), which catches inter-sample peaks a plain sample-peak reading
    misses."""
    import librosa

    if len(wav) == 0:
        return float("-inf")
    oversampled = librosa.resample(wav.astype(np.float32), orig_sr=sample_rate, target_sr=sample_rate * oversample)
    peak = float(np.max(np.abs(oversampled))) if len(oversampled) else 0.0
    return 20.0 * np.log10(max(peak, 1e-12))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", nargs="?", default=None, help="Path to the test video (default: first video in source/)")
    parser.add_argument("--target-lang", default="pt", help="Target language code (default: pt)")
    parser.add_argument("--draft", action="store_true", help="Use draft_mode (faster, lower-quality synthesis)")
    parser.add_argument(
        "--with-background",
        action="store_true",
        help="Mix in the source video's background audio (via demucs) before measuring -- "
        "off by default so loudness/WER metrics reflect the narration alone",
    )
    args = parser.parse_args()

    video_path = Path(args.video) if args.video else find_source_video()
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")

    def report(fraction: float, desc: str) -> None:
        print(f"  [{fraction * 100:5.1f}%] {desc}")

    print(f"1. Transcribing {video_path.name}...")
    language, rows = pl.transcribe_to_segments(
        str(video_path), target_lang=args.target_lang, auto_detect_speakers=False, progress_cb=report
    )
    print(f"   {len(rows)} sentence rows, source language={language}")

    segments = [
        {
            "label": row["voice"] or "narrator",
            "text": row["text"],
            "translated_text": row["translated_text"],
            "voice": row["voice"],
            "start": row["start"],
            "end": row["end"],
        }
        for row in rows
    ]

    print(f"2. Synthesizing ({'draft' if args.draft else 'full'} quality, background={'on' if args.with_background else 'off'})...")
    annotated, translated, (sample_rate, wav) = pl.synthesize_voiced_segments(
        segments,
        from_lang=None,
        target_lang=args.target_lang,
        progress_cb=report,
        draft_mode=args.draft,
        video_path=str(video_path) if args.with_background else None,
        keep_background=args.with_background,
    )

    rendered_path = EVAL_DIR / f"{timestamp}.wav"
    sf.write(rendered_path, wav, sample_rate)
    print(f"   saved rendered audio: {rendered_path}")

    print("3. Computing per-segment duration/compression metrics from the cache...")
    manifest = json.loads((pl.CACHE_DIR / "manifest.json").read_text(encoding="utf-8"))
    manifest_sample_rate = manifest["sample_rate"]
    placed = []
    for entry in manifest["segments"]:
        raw_wav = np.load(pl.CACHE_DIR / entry["file"])
        placed.append((entry.get("start"), entry.get("end"), raw_wav))
    segment_metrics = compute_segment_metrics(placed, manifest_sample_rate)

    # Attach text/speaker context for the CSV -- manifest order matches `segments`/`rows`
    # order 1:1 (transcribe_to_segments never emits empty rows, so nothing was filtered
    # differently between here and synthesize_voiced_segments's own internal loop).
    for metrics_row, source_row in zip(segment_metrics, rows):
        metrics_row["voice"] = source_row["voice"]
        metrics_row["text"] = source_row["text"]
        metrics_row["translated_text"] = source_row["translated_text"]

    print("4. Measuring whole-render loudness (integrated LUFS, true peak)...")
    import pyloudnorm as pyln

    try:
        meter = pyln.Meter(sample_rate)
        integrated_lufs = meter.integrated_loudness(wav.astype(np.float64))
    except Exception as e:  # pyloudnorm raises if the audio is too short for its block size
        print(f"   WARNING: could not measure integrated LUFS ({e})")
        integrated_lufs = None
    true_peak = true_peak_dbtp(wav, sample_rate)

    print("5. Round-trip WER: translating source transcript once, re-transcribing rendered audio...")
    full_source_text = " ".join(r["text"].strip() for r in rows if r["text"].strip())
    reference_translation = pl.translate_text(full_source_text, language, args.target_lang)

    whisper = pl.get_whisper_model()
    roundtrip_segments, _info = whisper.transcribe(
        str(rendered_path), beam_size=5, vad_filter=True, language=args.target_lang
    )
    roundtrip_transcript = " ".join(s.text.strip() for s in roundtrip_segments)

    import jiwer

    try:
        round_trip_wer = jiwer.wer(reference_translation, roundtrip_transcript)
    except Exception as e:  # e.g. empty reference/hypothesis
        print(f"   WARNING: could not compute WER ({e})")
        round_trip_wer = None

    report_data = {
        "timestamp": timestamp,
        "video_path": str(video_path),
        "source_language": language,
        "target_lang": args.target_lang,
        "draft_mode": args.draft,
        "with_background": args.with_background,
        "sample_rate": sample_rate,
        "segment_count": len(segment_metrics),
        "rendered_audio": str(rendered_path),
        "whole_render": {
            "integrated_lufs": integrated_lufs,
            "true_peak_dbtp": true_peak,
            "round_trip_wer": round_trip_wer,
            "reference_translation": reference_translation,
            "roundtrip_transcript": roundtrip_transcript,
        },
        "segments": segment_metrics,
    }

    json_path = EVAL_DIR / f"{timestamp}.json"
    json_path.write_text(json.dumps(report_data, indent=2, ensure_ascii=False), encoding="utf-8")

    csv_path = EVAL_DIR / f"{timestamp}.csv"
    csv_rows = sorted(segment_metrics, key=lambda r: abs(r["duration_error_seconds"] or 0), reverse=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "index", "start", "end", "voice", "source_duration_seconds", "natural_seconds",
                "final_seconds", "duration_error_seconds", "requested_compression_rate",
                "applied_compression_rate", "hit_max_compression_clamp", "text", "translated_text",
            ],
        )
        writer.writeheader()
        writer.writerows(csv_rows)

    print()
    print(f"Report: {json_path}")
    print(f"CSV (worst duration-error first): {csv_path}")
    print(f"Integrated LUFS: {integrated_lufs}")
    print(f"True peak: {true_peak:.2f} dBTP")
    print(f"Round-trip WER: {round_trip_wer}")
    clamped = sum(1 for r in segment_metrics if r["hit_max_compression_clamp"])
    print(f"Segments that hit the {pl.MAX_TIMELINE_COMPRESSION:.0%} compression clamp: {clamped}/{len(segment_metrics)}")


if __name__ == "__main__":
    main()
