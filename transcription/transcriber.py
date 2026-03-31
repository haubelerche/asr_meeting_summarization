"""
Stage 3: Speech-to-Text Transcription.

Supports two backends:
  - HuggingFace Transformers (default, works with CUDA 11.x and 12.x)
  - Faster-Whisper / CTranslate2 (optional, requires CUDA 12 on Windows)

Uses PhoWhisper-large for Vietnamese, or openai/whisper-large-v3 for multilingual.
"""

import logging
from dataclasses import dataclass, field

import numpy as np
import torch
from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq

import config
from preprocessing.vad_chunker import AudioChunk

logger = logging.getLogger(__name__)


@dataclass
class WordInfo:
    """A single word with its timestamp."""
    word: str
    start: float  # seconds (absolute, in original audio)
    end: float    # seconds (absolute, in original audio)


@dataclass
class TranscriptionSegment:
    """A transcribed segment (usually a sentence or phrase)."""
    start: float             # seconds (absolute, in original audio)
    end: float               # seconds (absolute, in original audio)
    text: str
    words: list[WordInfo] = field(default_factory=list)


class WhisperTranscriber:
    """Whisper ASR using HuggingFace Transformers (GPU-compatible with any CUDA version)."""

    def __init__(self, model_id: str = None, language: str = None):
        self.model_id = model_id or config.WHISPER_MODEL_ID
        self.language = language or config.WHISPER_LANGUAGE
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        logger.info(f"Loading model: {self.model_id}")
        logger.info(f"Device: {self.device} | Language: {self.language}")

        self.processor = AutoProcessor.from_pretrained(self.model_id)

        # Load in float16 on GPU for memory efficiency and speed
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            self.model_id, torch_dtype=self.dtype
        )
        self.model.to(self.device)
        self.model.eval()

        logger.info("Model loaded successfully.")

    def transcribe_chunk(self, chunk: AudioChunk) -> list[TranscriptionSegment]:
        """Transcribe a single audio chunk. Returns segments with approximate timestamps."""

        # Split chunk into 30s sub-chunks for Whisper's fixed context window
        sub_chunk_duration = 30  # seconds
        sub_chunk_size = sub_chunk_duration * config.SAMPLE_RATE
        segments_out = []

        for sub_start in range(0, len(chunk.audio), sub_chunk_size):
            sub_audio = chunk.audio[sub_start : sub_start + sub_chunk_size]
            sub_offset = chunk.offset + (sub_start / config.SAMPLE_RATE)

            input_features = self.processor(
                sub_audio,
                sampling_rate=config.SAMPLE_RATE,
                return_tensors="pt"
            ).input_features.to(self.device, dtype=self.dtype)

            forced_decoder_ids = self.processor.get_decoder_prompt_ids(
                language=self.language, task="transcribe"
            )

            with torch.no_grad():
                predicted_ids = self.model.generate(
                    input_features,
                    max_new_tokens=224,
                    forced_decoder_ids=forced_decoder_ids,
                )

            # Decode text
            text = self.processor.batch_decode(
                predicted_ids, skip_special_tokens=True
            )[0].strip()

            if text:
                sub_duration = len(sub_audio) / config.SAMPLE_RATE
                seg = TranscriptionSegment(
                    start=round(sub_offset, 3),
                    end=round(sub_offset + sub_duration, 3),
                    text=text,
                    words=[]  # Transformers backend doesn't provide word-level timestamps easily
                )
                segments_out.append(seg)

        return segments_out


def transcribe_all(
    chunks: list[AudioChunk],
    use_fast_model: bool = False,
    language: str | None = None
) -> list[TranscriptionSegment]:
    """
    Transcribe all audio chunks sequentially.
    Returns all transcription segments sorted by start time.
    """
    # Select model
    if use_fast_model:
        model_id = "openai/whisper-large-v3"
    else:
        model_id = config.WHISPER_MODEL_ID

    lang = language or config.WHISPER_LANGUAGE

    transcriber = WhisperTranscriber(model_id=model_id, language=lang)
    all_segments = []

    for i, chunk in enumerate(chunks):
        logger.info(
            f"Transcribing chunk {i+1}/{len(chunks)} "
            f"(offset={chunk.offset:.1f}s, duration={chunk.duration:.1f}s)..."
        )

        chunk_segments = transcriber.transcribe_chunk(chunk)
        all_segments.extend(chunk_segments)

        # Log preview
        for seg in chunk_segments[:2]:
            preview = seg.text[:80] + ("..." if len(seg.text) > 80 else "")
            logger.info(f"  [{seg.start:.1f}s - {seg.end:.1f}s] {preview}")
        if len(chunk_segments) > 2:
            logger.info(f"  ... and {len(chunk_segments) - 2} more segments")

    # Sort by start time
    all_segments.sort(key=lambda s: s.start)

    logger.info(f"Transcription complete: {len(all_segments)} segments")
    return all_segments
