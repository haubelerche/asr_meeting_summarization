"""
Stage 1: Voice Activity Detection (VAD) & Smart Audio Chunking.

Uses Silero VAD to detect speech segments, removes long silences,
and splits audio into smart chunks (~10-15 min) at silence boundaries
to avoid cutting mid-sentence.
"""

import logging
from dataclasses import dataclass, field

import numpy as np
import torch
import librosa

import config

logger = logging.getLogger(__name__)


@dataclass
class AudioChunk:
    """A chunk of audio with its position in the original file."""
    audio: np.ndarray             # Audio samples (16kHz mono)
    offset: float                 # Start time in the original file (seconds)
    duration: float               # Duration of this chunk (seconds)
    index: int = 0                # Chunk index


@dataclass
class SpeechSegment:
    """A detected speech segment from VAD."""
    start: float   # seconds
    end: float     # seconds


def load_audio(file_path: str) -> np.ndarray:
    """Load and resample audio to 16kHz mono."""
    logger.info(f"Loading audio: {file_path}")
    audio, _ = librosa.load(file_path, sr=config.SAMPLE_RATE, mono=True)
    duration = len(audio) / config.SAMPLE_RATE
    logger.info(f"Audio loaded: {duration:.1f}s ({duration/60:.1f} min), sample rate: {config.SAMPLE_RATE}Hz")
    return audio


def detect_speech_segments(audio: np.ndarray) -> list[SpeechSegment]:
    """
    Run Silero VAD on the full audio to detect speech segments.
    Returns a list of SpeechSegment with start/end times.
    """
    logger.info("Running Silero VAD for speech detection...")

    # Load Silero VAD model
    model, utils = torch.hub.load(
        repo_or_dir='snakers4/silero-vad',
        model='silero_vad',
        force_reload=False,
        trust_repo=True
    )
    get_speech_timestamps = utils[0]

    # Convert to torch tensor
    audio_tensor = torch.from_numpy(audio).float()

    # Get speech timestamps (in samples)
    speech_timestamps = get_speech_timestamps(
        audio_tensor,
        model,
        threshold=config.VAD_THRESHOLD,
        min_silence_duration_ms=int(config.MIN_SILENCE_DURATION * 1000),
        speech_pad_ms=config.SPEECH_PAD_MS,
        sampling_rate=config.SAMPLE_RATE,
        return_seconds=False
    )

    # Convert sample indices to seconds
    segments = []
    for ts in speech_timestamps:
        seg = SpeechSegment(
            start=ts['start'] / config.SAMPLE_RATE,
            end=ts['end'] / config.SAMPLE_RATE
        )
        segments.append(seg)

    total_speech = sum(s.end - s.start for s in segments)
    total_duration = len(audio) / config.SAMPLE_RATE
    silence_removed = total_duration - total_speech

    logger.info(
        f"VAD result: {len(segments)} speech segments, "
        f"total speech: {total_speech:.1f}s, "
        f"silence removed: {silence_removed:.1f}s ({silence_removed/total_duration*100:.0f}%)"
    )

    return segments


def smart_chunk(
    audio: np.ndarray,
    speech_segments: list[SpeechSegment],
) -> list[AudioChunk]:
    """
    Group speech segments into smart chunks of ~TARGET_CHUNK_DURATION.
    Split points are placed at silence gaps >= MIN_SPLIT_SILENCE
    to avoid cutting mid-sentence.
    """
    if not speech_segments:
        logger.warning("No speech segments detected!")
        return []

    target = config.TARGET_CHUNK_DURATION
    max_dur = config.MAX_CHUNK_DURATION
    sr = config.SAMPLE_RATE

    chunks = []
    current_start = speech_segments[0].start
    current_end = speech_segments[0].end

    for i in range(1, len(speech_segments)):
        seg = speech_segments[i]
        gap = seg.start - current_end  # silence gap between segments
        elapsed = current_end - current_start

        # Should we split here?
        should_split = (
            (elapsed >= target and gap >= config.MIN_SPLIT_SILENCE) or
            (elapsed >= max_dur)  # force split at max duration
        )

        if should_split:
            # Finalize current chunk
            start_sample = max(0, int(current_start * sr))
            end_sample = min(len(audio), int(current_end * sr))
            chunk_audio = audio[start_sample:end_sample]

            chunks.append(AudioChunk(
                audio=chunk_audio,
                offset=current_start,
                duration=current_end - current_start,
                index=len(chunks)
            ))

            # Start new chunk
            current_start = seg.start
            current_end = seg.end
        else:
            # Extend current chunk to include this segment (keep the silence between)
            current_end = seg.end

    # Don't forget the last chunk
    start_sample = max(0, int(current_start * sr))
    end_sample = min(len(audio), int(current_end * sr))
    chunk_audio = audio[start_sample:end_sample]

    chunks.append(AudioChunk(
        audio=chunk_audio,
        offset=current_start,
        duration=current_end - current_start,
        index=len(chunks)
    ))

    logger.info(
        f"Smart chunking: {len(chunks)} chunks created "
        f"(target: {target/60:.0f}min, max: {max_dur/60:.0f}min)"
    )
    for i, c in enumerate(chunks):
        logger.info(f"  Chunk {i}: offset={c.offset:.1f}s, duration={c.duration:.1f}s ({c.duration/60:.1f}min)")

    return chunks


def process(audio_path: str) -> tuple[np.ndarray, list[AudioChunk]]:
    """
    Full Stage 1 pipeline: load audio → VAD → smart chunking.
    Returns (full_audio, chunks).
    """
    audio = load_audio(audio_path)
    speech_segments = detect_speech_segments(audio)
    chunks = smart_chunk(audio, speech_segments)
    return audio, chunks
