"""
Alignment Utility: Merge Speaker Diarization + Transcription.

Takes the diarization timeline (WHO speaks WHEN) and transcription segments
(WHAT was said WHEN), then merges them using overlap matching to produce
a unified transcript with speaker labels.
"""

import json
import os
import logging
from dataclasses import dataclass, field, asdict

from diarization.speaker_diarizer import DiarizationSegment
from transcription.transcriber import TranscriptionSegment, WordInfo

import config

logger = logging.getLogger(__name__)


@dataclass
class AlignedSegment:
    """A transcript segment with speaker attribution."""
    speaker: str
    start: float
    end: float
    text: str
    words: list[dict] = field(default_factory=list)


def _compute_overlap(seg_start: float, seg_end: float, 
                      dia_start: float, dia_end: float) -> float:
    """Compute the overlap duration between two time intervals."""
    overlap_start = max(seg_start, dia_start)
    overlap_end = min(seg_end, dia_end)
    return max(0.0, overlap_end - overlap_start)


def align(
    transcription_segments: list[TranscriptionSegment],
    diarization_segments: list[DiarizationSegment]
) -> list[AlignedSegment]:
    """
    Assign a speaker to each transcription segment based on 
    maximum overlap with diarization segments.
    """
    logger.info(
        f"Aligning {len(transcription_segments)} transcription segments "
        f"with {len(diarization_segments)} diarization segments..."
    )

    aligned = []

    for tseg in transcription_segments:
        best_speaker = "UNKNOWN"
        best_overlap = 0.0

        for dseg in diarization_segments:
            # Quick reject: no possible overlap
            if dseg.end < tseg.start or dseg.start > tseg.end:
                continue

            overlap = _compute_overlap(tseg.start, tseg.end, dseg.start, dseg.end)
            if overlap > best_overlap:
                best_overlap = overlap
                best_speaker = dseg.speaker

        # Convert words to dicts for JSON serialization
        words_data = [
            {"word": w.word, "start": w.start, "end": w.end}
            for w in tseg.words
        ]

        aligned.append(AlignedSegment(
            speaker=best_speaker,
            start=tseg.start,
            end=tseg.end,
            text=tseg.text,
            words=words_data
        ))

    # Merge consecutive segments from the same speaker
    merged = _merge_consecutive(aligned)

    logger.info(f"Alignment complete: {len(merged)} merged segments")
    return merged


def _merge_consecutive(segments: list[AlignedSegment]) -> list[AlignedSegment]:
    """Merge consecutive segments from the same speaker into one."""
    if not segments:
        return []

    merged = [segments[0]]

    for seg in segments[1:]:
        prev = merged[-1]
        # Merge if same speaker and gap < 2 seconds
        if seg.speaker == prev.speaker and (seg.start - prev.end) < 2.0:
            prev.end = seg.end
            prev.text = prev.text + " " + seg.text
            prev.words.extend(seg.words)
        else:
            merged.append(seg)

    return merged


def format_timestamp(seconds: float) -> str:
    """Format seconds to HH:MM:SS."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def export_json(segments: list[AlignedSegment], output_path: str):
    """Export aligned segments to structured JSON file."""
    data = {
        "segments": [
            {
                "speaker": seg.speaker,
                "start": seg.start,
                "end": seg.end,
                "text": seg.text,
                "words": seg.words
            }
            for seg in segments
        ]
    }

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    logger.info(f"Transcript JSON saved: {output_path}")


def export_text(segments: list[AlignedSegment], output_path: str):
    """Export a human-readable text transcript with speaker labels and timestamps."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    lines = []
    for seg in segments:
        ts = f"[{format_timestamp(seg.start)} - {format_timestamp(seg.end)}]"
        lines.append(f"{seg.speaker} {ts}:")
        lines.append(f"  {seg.text}")
        lines.append("")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    logger.info(f"Transcript TXT saved: {output_path}")
