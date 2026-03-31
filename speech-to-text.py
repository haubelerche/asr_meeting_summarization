"""
Speech-to-Text using PhoWhisper-large (vinai)
Transcribe Vietnamese audio file and save raw transcript.
"""

import os
import torch
import librosa
import numpy as np
from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq

# === Configuration ===
AUDIO_FILE = os.path.join(os.path.dirname(__file__), "họp vin.mp3")
OUTPUT_FILE = os.path.join(os.path.dirname(__file__), "transcript_raw.txt")
MODEL_ID = "vinai/PhoWhisper-large"
CHUNK_DURATION = 30  # seconds per chunk
SAMPLE_RATE = 16000   # Whisper expects 16kHz

def load_model():
    """Load PhoWhisper-large model and processor."""
    print(f"[INFO] Loading model: {MODEL_ID}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Using device: {device}")

    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(MODEL_ID).to(device)
    model.eval()

    print("[INFO] Model loaded successfully.")
    return processor, model, device


def load_audio(file_path):
    """Load and resample audio to 16kHz mono."""
    print(f"[INFO] Loading audio: {file_path}")
    audio, sr = librosa.load(file_path, sr=SAMPLE_RATE, mono=True)
    duration = len(audio) / SAMPLE_RATE
    print(f"[INFO] Audio loaded: {duration:.1f}s, sample rate: {SAMPLE_RATE}Hz")
    return audio


def chunk_audio(audio, chunk_duration=CHUNK_DURATION, sr=SAMPLE_RATE):
    """Split audio into fixed-length chunks."""
    chunk_size = chunk_duration * sr
    chunks = []
    for start in range(0, len(audio), chunk_size):
        chunk = audio[start : start + chunk_size]
        chunks.append(chunk)
    print(f"[INFO] Split into {len(chunks)} chunks ({chunk_duration}s each)")
    return chunks


def transcribe(processor, model, device, audio_chunks):
    """Transcribe each audio chunk and return combined text."""
    transcripts = []
    total = len(audio_chunks)

    for i, chunk in enumerate(audio_chunks):
        print(f"[INFO] Transcribing chunk {i + 1}/{total}...")

        # Prepare input features
        input_features = processor(
            chunk,
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt"
        ).input_features.to(device)

        # Generate — PhoWhisper handles Vietnamese via forced_decoder_ids
        forced_decoder_ids = processor.get_decoder_prompt_ids(
            language="vi", task="transcribe"
        )
        with torch.no_grad():
            predicted_ids = model.generate(
                input_features,
                max_new_tokens=224,
                forced_decoder_ids=forced_decoder_ids,
            )

        # Decode
        text = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
        transcripts.append(text.strip())
        print(f"    -> \"{text.strip()[:80]}{'...' if len(text.strip()) > 80 else ''}\"")

    full_transcript = " ".join(transcripts)
    return full_transcript


def main():
    # Load model
    processor, model, device = load_model()

    # Load audio
    audio = load_audio(AUDIO_FILE)

    # Chunk audio
    chunks = chunk_audio(audio)

    # Transcribe
    print("[INFO] Starting transcription...")
    transcript = transcribe(processor, model, device, chunks)

    # Save output
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write(transcript)

    print(f"\n[DONE] Transcript saved to: {OUTPUT_FILE}")
    print(f"[DONE] Total characters: {len(transcript)}")
    print("\n--- Preview (first 500 chars) ---")
    print(transcript[:500])


if __name__ == "__main__":
    main()
