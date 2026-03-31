"""
Meeting Notes & Summarization Pipeline — Main Orchestrator.

End-to-end pipeline for Vietnamese long-duration meetings (1-3 hours):
  Stage 1: Audio Preprocessing (VAD + Smart Chunking)
  Stage 2: Speaker Diarization (pyannote.audio)
  Stage 3: Transcription (Faster-Whisper / PhoWhisper-large)
  Stage 4: Alignment (merge diarization + transcription)
  Stage 5: Map-Reduce Summarization (Gemini LLM)

Usage:
    python main.py --input "path/to/audio.mp3"
    python main.py --input "path/to/audio.mp3" --num-speakers 3
"""

import argparse
import logging
import os
import sys
import time

import config


def setup_logging():
    """Configure logging with timestamps and progress info."""
    logging.basicConfig(
        level=getattr(logging, config.LOG_LEVEL),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        handlers=[
            logging.StreamHandler(sys.stdout),
        ]
    )


def main():
    parser = argparse.ArgumentParser(
        description="Meeting Notes & Summarization Pipeline for Vietnamese meetings"
    )
    parser.add_argument(
        "--input", "-i",
        required=True,
        help="Path to audio file (mp3, wav, etc.)"
    )
    parser.add_argument(
        "--num-speakers", "-n",
        type=int,
        default=None,
        help="Number of speakers (optional, auto-detect if not set)"
    )
    parser.add_argument(
        "--output-dir", "-o",
        default=None,
        help=f"Output directory (default: {config.OUTPUT_DIR})"
    )
    parser.add_argument(
        "--skip-diarization",
        action="store_true",
        help="Skip speaker diarization (all text assigned to SPEAKER_00)"
    )
    parser.add_argument(
        "--skip-summarization",
        action="store_true",
        help="Skip LLM summarization (only produce transcript)"
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Use built-in large-v3 model (faster on CPU, works for all languages)"
    )
    parser.add_argument(
        "--lang",
        default=None,
        help="Language code (e.g. 'vi', 'en'). Default: auto-detect"
    )

    args = parser.parse_args()
    setup_logging()
    logger = logging.getLogger("pipeline")

    # Resolve paths
    audio_path = os.path.abspath(args.input)
    output_dir = args.output_dir or config.OUTPUT_DIR
    os.makedirs(output_dir, exist_ok=True)

    if not os.path.exists(audio_path):
        logger.error(f"Audio file not found: {audio_path}")
        sys.exit(1)

    logger.info("=" * 60)
    logger.info("MEETING NOTES & SUMMARIZATION PIPELINE")
    logger.info("=" * 60)
    logger.info(f"Input: {audio_path}")
    logger.info(f"Output: {output_dir}")
    logger.info("")

    pipeline_start = time.time()

    # ──────────────────────────────────────────
    # STAGE 1: Audio Preprocessing (VAD + Smart Chunking)
    # ──────────────────────────────────────────
    logger.info("━" * 50)
    logger.info("STAGE 1/5: Audio Preprocessing (VAD + Smart Chunking)")
    logger.info("━" * 50)

    from preprocessing.vad_chunker import process as vad_process
    full_audio, audio_chunks = vad_process(audio_path)
    total_duration = len(full_audio) / config.SAMPLE_RATE

    logger.info(f"✓ Stage 1 complete: {len(audio_chunks)} chunks ready\n")

    # ──────────────────────────────────────────
    # STAGE 2: Speaker Diarization
    # ──────────────────────────────────────────
    logger.info("━" * 50)
    logger.info("STAGE 2/5: Speaker Diarization")
    logger.info("━" * 50)

    if args.skip_diarization:
        logger.info("Diarization SKIPPED (--skip-diarization flag)")
        from diarization.speaker_diarizer import DiarizationSegment
        # Create a single segment covering the entire audio
        diarization_segments = [
            DiarizationSegment(start=0.0, end=total_duration, speaker="SPEAKER_00")
        ]
    else:
        from diarization.speaker_diarizer import run_diarization
        diarization_segments = run_diarization(audio_path, num_speakers=args.num_speakers)

    logger.info(f"✓ Stage 2 complete: {len(diarization_segments)} diarization segments\n")

    # ──────────────────────────────────────────
    # STAGE 3: Transcription (Faster-Whisper)
    # ──────────────────────────────────────────
    logger.info("━" * 50)
    logger.info("STAGE 3/5: Transcription (Faster-Whisper)")
    logger.info("━" * 50)

    from transcription.transcriber import transcribe_all
    transcription_segments = transcribe_all(
        audio_chunks,
        use_fast_model=args.fast,
        language=args.lang
    )

    logger.info(f"✓ Stage 3 complete: {len(transcription_segments)} transcription segments\n")

    # ──────────────────────────────────────────
    # STAGE 4: Alignment (merge diarization + transcription)
    # ──────────────────────────────────────────
    logger.info("━" * 50)
    logger.info("STAGE 4/5: Aligning Speakers with Transcript")
    logger.info("━" * 50)

    from utils.alignment import align, export_json, export_text
    aligned_segments = align(transcription_segments, diarization_segments)

    # Export transcript outputs
    json_path = os.path.join(output_dir, "transcript.json")
    txt_path = os.path.join(output_dir, "transcript.txt")
    export_json(aligned_segments, json_path)
    export_text(aligned_segments, txt_path)

    logger.info(f"✓ Stage 4 complete: {len(aligned_segments)} aligned segments\n")

    # ──────────────────────────────────────────
    # STAGE 5: Map-Reduce Summarization
    # ──────────────────────────────────────────
    logger.info("━" * 50)
    logger.info("STAGE 5/5: Map-Reduce Summarization (Gemini)")
    logger.info("━" * 50)

    if args.skip_summarization:
        logger.info("Summarization SKIPPED (--skip-summarization flag)")
        meeting_minutes = None
    else:
        from summarization.map_reduce import summarize
        meeting_minutes = summarize(aligned_segments, total_duration)

        # Save meeting minutes
        minutes_path = os.path.join(output_dir, "meeting_minutes.md")
        with open(minutes_path, "w", encoding="utf-8") as f:
            f.write(meeting_minutes)
        logger.info(f"Meeting minutes saved: {minutes_path}")

    logger.info(f"✓ Stage 5 complete\n")

    # ──────────────────────────────────────────
    # DONE
    # ──────────────────────────────────────────
    elapsed = time.time() - pipeline_start
    elapsed_min = elapsed / 60

    logger.info("=" * 60)
    logger.info("PIPELINE COMPLETE")
    logger.info("=" * 60)
    logger.info(f"Total time: {elapsed_min:.1f} minutes")
    logger.info(f"Audio duration: {total_duration/60:.1f} minutes")
    logger.info(f"Processing ratio: {elapsed/total_duration:.2f}x realtime")
    logger.info("")
    logger.info("Output files:")
    logger.info(f"  📄 Transcript (JSON): {json_path}")
    logger.info(f"  📄 Transcript (TXT):  {txt_path}")
    if meeting_minutes:
        logger.info(f"  📄 Meeting Minutes:   {minutes_path}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
