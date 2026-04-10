"""
src/audio_utils.py — Voice input transcription helper
=================================================================
Provides
--------
load_whisper_model()
    Cached loader — loads the Whisper processor + model once.
    Reuses the same model already set up.

transcribe_audio(audio_bytes) -> str
    Converts raw audio bytes (from st.audio_input) to an Arabic
    text string using Whisper large-v3-turbo.

    Pipeline
    --------
    audio_bytes (WAV/WebM/OGG)
        │
        ▼  soundfile / librosa  →  float32 numpy array @ 16 kHz
        │
        ▼  Whisper processor   →  log-mel features
        │
        ▼  model.generate()   →  token ids  (language=arabic)
        │
        ▼  processor.decode() →  Arabic text string

Design notes
------------
* No torchcodec / FFmpeg dependency — audio is loaded with soundfile
  then librosa as fallback.
* The Whisper model is the SAME checkpoint
  (openai/whisper-large-v3-turbo) so no extra download is needed
  after the first run.
* Thread-safe for Streamlit — the function is stateless; only the
  model loading step uses a module-level cache.
"""

from __future__ import annotations

import io
import tempfile
import warnings
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch

warnings.filterwarnings("ignore")

# ── Whisper model ID ───────────────────────────────────────
WHISPER_MODEL_ID: str = "openai/whisper-large-v3-turbo"
TARGET_SR:        int = 16_000   # Whisper expects 16 kHz

# ── Module-level singleton ────────────────────────────────────────────────────
_whisper_model     = None
_whisper_processor = None


# ── Model loader ──────────────────────────────────────────────────────────────

def load_whisper_model(model_id: str = WHISPER_MODEL_ID):
    """
    Load Whisper processor + model, caching in module-level singletons.

    Subsequent calls return the cached objects immediately.

    Parameters
    ----------
    model_id : HuggingFace model ID (default: whisper-large-v3-turbo).

    Returns
    -------
    Tuple[AutoProcessor, AutoModelForSpeechSeq2Seq]
    """
    global _whisper_model, _whisper_processor

    if _whisper_model is not None and _whisper_processor is not None:
        return _whisper_processor, _whisper_model

    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    device      = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    _whisper_processor = AutoProcessor.from_pretrained(model_id)
    _whisper_model     = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
        use_safetensors=True,
        attn_implementation="eager",   # safe for CPU
    )
    _whisper_model.to(device)
    _whisper_model.eval()

    return _whisper_processor, _whisper_model


# ── Audio loading helper ──────────────────────────────────────────────────────

def _load_audio_bytes(audio_bytes: bytes) -> Tuple[np.ndarray, int]:
    """
    Load raw audio bytes to a float32 numpy waveform at TARGET_SR.

    Tries soundfile first (supports WAV, FLAC, OGG), then falls back
    to librosa (supports MP3, WebM, M4A via audioread).

    Parameters
    ----------
    audio_bytes : Raw bytes from st.audio_input or any audio source.

    Returns
    -------
    Tuple[np.ndarray, int] — (mono float32 waveform, sample_rate)

    Raises
    ------
    ValueError — if the bytes cannot be decoded.
    """
    import librosa
    import soundfile as sf

    # Attempt 1: soundfile (fast, no FFmpeg needed, handles WAV/OGG/FLAC)
    try:
        buf = io.BytesIO(audio_bytes)
        waveform, sr = sf.read(buf, always_2d=True)
        waveform = waveform.mean(axis=1).astype(np.float32)   # stereo → mono
        if sr != TARGET_SR:
            waveform = librosa.resample(waveform, orig_sr=sr, target_sr=TARGET_SR)
        return waveform, TARGET_SR
    except Exception:
        pass

    # Attempt 2: write to temp file and let librosa decode (handles WebM/M4A)
    try:
        suffix = _guess_suffix(audio_bytes)
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name
        waveform, _ = librosa.load(tmp_path, sr=TARGET_SR, mono=True, dtype=np.float32)
        Path(tmp_path).unlink(missing_ok=True)
        return waveform, TARGET_SR
    except Exception as e:
        raise ValueError(f"Could not decode audio bytes: {e}") from e


def _guess_suffix(audio_bytes: bytes) -> str:
    """Guess audio file extension from magic bytes."""
    if audio_bytes[:4] == b"RIFF":
        return ".wav"
    if audio_bytes[:4] == b"OggS":
        return ".ogg"
    if audio_bytes[:3] == b"ID3" or audio_bytes[:2] == b"\xff\xfb":
        return ".mp3"
    if audio_bytes[:4] == b"\x1a\x45\xdf\xa3":
        return ".webm"
    return ".wav"   # safe default


# ── Main transcription function ───────────────────────────────────────────────

def transcribe_audio(
    audio_bytes: bytes,
    language:    str = "arabic",
    model_id:    str = WHISPER_MODEL_ID,
) -> str:
    """
    Transcribe raw audio bytes to text using Whisper.

    This is the only function the Streamlit app needs to call.

    Parameters
    ----------
    audio_bytes : Raw audio bytes from st.audio_input (WAV / WebM / OGG).
    language    : Target language for forced decoding (default "arabic").
    model_id    : Whisper model to use (default: whisper-large-v3-turbo).

    Returns
    -------
    str — Transcribed text. Empty string on failure.

    Raises
    ------
    ValueError — if audio_bytes is empty or too short.
    RuntimeError — if the model or transcription fails.

    Example
    -------
    >>> audio_data = uploaded_file.read()   # from st.audio_input
    >>> text = transcribe_audio(audio_data)
    >>> print(text)   # "الظلم في القرى"
    """
    if not audio_bytes:
        raise ValueError("audio_bytes is empty — nothing to transcribe.")

    if len(audio_bytes) < 1000:
        raise ValueError(
            f"Audio too short ({len(audio_bytes)} bytes). "
            "Please record at least 1–2 seconds."
        )

    # ── Step 1: Load audio ────────────────────────────────────
    waveform, sr = _load_audio_bytes(audio_bytes)

    if len(waveform) < sr * 0.5:   # less than 0.5 s
        raise ValueError("Recording is too short. Please speak for at least 1 second.")

    # ── Step 2: Load model ────────────────────────────────────
    processor, model = load_whisper_model(model_id)
    device      = next(model.parameters()).device
    torch_dtype = next(model.parameters()).dtype

    # ── Step 3: Extract mel features ─────────────────────────
    inputs         = processor(waveform, sampling_rate=TARGET_SR, return_tensors="pt")
    input_features = inputs.input_features.to(device=device, dtype=torch_dtype)

    # ── Step 4: Generate tokens ───────────────────────────────
    forced_ids = processor.get_decoder_prompt_ids(
        language=language,
        task="transcribe",
    )

    with torch.no_grad():
        predicted_ids = model.generate(
            input_features,
            forced_decoder_ids=forced_ids,
            return_timestamps=False,
        )

    # ── Step 5: Decode to text ────────────────────────────────
    transcription = processor.batch_decode(
        predicted_ids,
        skip_special_tokens=True,
    )[0].strip()

    return transcription


# ── Utility: is Whisper already loaded? ──────────────────────────────────────

def is_whisper_loaded() -> bool:
    """Return True if the Whisper model is already in memory."""
    return _whisper_model is not None
