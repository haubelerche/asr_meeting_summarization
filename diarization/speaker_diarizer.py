"""
Stage 2: Speaker Diarization using pyannote.audio.

Identifies WHO is speaking WHEN in the full audio file.
Outputs a timeline of (start, end, speaker_label) segments.
"""

import logging
from dataclasses import dataclass

import torch

import config

logger = logging.getLogger(__name__)


@dataclass
class DiarizationSegment:
    """A segment where a specific speaker is talking."""
    start: float      # seconds
    end: float        # seconds
    speaker: str      # e.g. "SPEAKER_00", "SPEAKER_01"


def run_diarization(audio_path: str, num_speakers: int | None = None) -> list[DiarizationSegment]:
    """
    Run pyannote.audio speaker diarization on the full audio file.
    
    Args:
        audio_path: Path to audio file.
        num_speakers: Optional. Exact number of speakers if known.
        
    Returns:
        List of DiarizationSegment sorted by start time.
    """
    from pyannote.audio import Pipeline

    if not config.HF_TOKEN:
        raise ValueError(
            "HF_TOKEN is required for pyannote.audio. "
            "Set it in .env or as environment variable."
        )

    logger.info(f"Loading diarization model: {config.DIARIZATION_MODEL}")
    
    pipeline = Pipeline.from_pretrained(
        config.DIARIZATION_MODEL,
        use_auth_token=config.HF_TOKEN
    )

    # Use GPU if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pipeline.to(device)
    logger.info(f"Diarization running on: {device}")

    # Run diarization
    logger.info("Running speaker diarization (this may take a while)...")
    
    diarization_params = {}
    ns = num_speakers or config.NUM_SPEAKERS
    if ns is not None:
        diarization_params["num_speakers"] = ns
        logger.info(f"  Using fixed num_speakers={ns}")

    diarization = pipeline(audio_path, **diarization_params)

    # Extract segments
    segments = []
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        segments.append(DiarizationSegment(
            start=turn.start,
            end=turn.end,
            speaker=speaker
        ))

    # Sort by start time
    segments.sort(key=lambda s: s.start)

    # Log summary
    speakers = set(s.speaker for s in segments)
    logger.info(
        f"Diarization complete: {len(segments)} segments, "
        f"{len(speakers)} speakers detected: {sorted(speakers)}"
    )
    for spk in sorted(speakers):
        total = sum(s.end - s.start for s in segments if s.speaker == spk)
        logger.info(f"  {spk}: {total:.1f}s ({total/60:.1f}min)")

    return segments
