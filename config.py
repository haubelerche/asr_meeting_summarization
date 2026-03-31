"""
Centralized configuration for Meeting Notes & Summarization Pipeline.
All settings are managed here. API keys are loaded from environment variables or .env file.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

# ──────────────────────────────────────────────
# Audio Settings
# ──────────────────────────────────────────────
SAMPLE_RATE = 16000  # Whisper expects 16kHz

# ──────────────────────────────────────────────
# VAD Settings (Silero VAD)
# ──────────────────────────────────────────────
VAD_THRESHOLD = 0.5           # Speech probability threshold
MIN_SILENCE_DURATION = 1.5    # Seconds — silences shorter than this are kept
SPEECH_PAD_MS = 300           # Padding around detected speech (ms)

# ──────────────────────────────────────────────
# Chunking Settings
# ──────────────────────────────────────────────
TARGET_CHUNK_DURATION = 600   # Target chunk size: 10 minutes (seconds)
MAX_CHUNK_DURATION = 900      # Max chunk size: 15 minutes (seconds)
MIN_SPLIT_SILENCE = 0.5       # Minimum silence gap (seconds) to use as chunk split point

# ──────────────────────────────────────────────
# Whisper (Transcription) Settings
# ──────────────────────────────────────────────
WHISPER_MODEL_ID = "vinai/PhoWhisper-large"
WHISPER_MODEL_CT2 = "kiendt/PhoWhisper-large-ct2"  # CTranslate2 format for faster-whisper
WHISPER_MODEL_FAST = "large-v3"                    # Built-in faster-whisper model (fast on CPU)
WHISPER_LANGUAGE = "vi"
WHISPER_BEAM_SIZE = 5
WHISPER_COMPUTE_TYPE = "int8_float16"  # "float16" requires CUDA 12; "int8_float16" works on CUDA 11.8

# ──────────────────────────────────────────────
# Speaker Diarization Settings (pyannote.audio)
# ──────────────────────────────────────────────
HF_TOKEN = os.getenv("HF_TOKEN", "")
DIARIZATION_MODEL = "pyannote/speaker-diarization-3.1"
NUM_SPEAKERS = None  # Set to int if known, else None for auto-detect

# ──────────────────────────────────────────────
# LLM Summarization Settings
# ──────────────────────────────────────────────
LLM_BACKEND = "openai"  # "openai" or "gemini"
SUMMARY_CHUNK_MINUTES = 15  # Split transcript into ~15min parts for Map phase

# Google Gemini
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = "gemini-2.0-flash"

# OpenAI
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = "gpt-4o-mini"

# ──────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────
LOG_LEVEL = "INFO"
