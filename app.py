"""EchoTrace AI – Streamlit web interface.

Upload an audio file to detect synthetic speech artifacts and view
an interactive Evidence Map of flagged temporal segments.
"""

from __future__ import annotations

from pathlib import Path
import tempfile

import Jabberjay
from classifier import aggregate_score, analyse_slices, global_verdict
from hero import render_analyze_anchor, render_hero
import librosa
from main_section import (
    AnalysisProgress,
    _build_evidence_map,  # noqa: F401 – re-exported for existing tests
    _fmt,  # noqa: F401 – re-exported for existing tests
    decoding_spinner,
    render_empty_state,
    render_player_card,
    render_results,
    render_source_selector,
)
import numpy as np
from slicer import Slice, slice_audio
import soundfile as sf
import streamlit as st

SUPPORTED_FORMATS = ("wav", "mp3", "m4a", "ogg")
TARGET_SAMPLE_RATE = 16_000


@st.cache_resource
def _get_jabberjay() -> Jabberjay.Jabberjay:
    """Return a cached Jabberjay instance (loads weights once per server lifetime)."""
    return Jabberjay.Jabberjay()


def _load_audio_as_mono_16k(uploaded_file) -> tuple[np.ndarray, int]:
    """Read an uploaded file into a 1-D float32 numpy array at 16 kHz mono."""
    suffix = Path(uploaded_file.name).suffix.lstrip(".").lower()
    if suffix not in SUPPORTED_FORMATS:
        raise ValueError(f"Unsupported format: .{suffix}")

    raw = uploaded_file.read()
    with tempfile.NamedTemporaryFile(suffix=f".{suffix}", delete=False) as tmp:
        tmp.write(raw)
        tmp_path = Path(tmp.name)

    try:
        audio, orig_sr = sf.read(tmp_path, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
    except sf.LibsndfileError:
        audio, orig_sr = librosa.load(str(tmp_path), sr=None, mono=True)

    if orig_sr != TARGET_SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=orig_sr, target_sr=TARGET_SAMPLE_RATE)

    return audio.astype(np.float32), TARGET_SAMPLE_RATE


def main() -> None:
    st.set_page_config(
        page_title="EchoTrace AI – Synthetic Speech Detector",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    # Render standalone hero & anchor
    render_hero()
    render_analyze_anchor()

    # ---- Input Selection Section ----
    selection = render_source_selector(SUPPORTED_FORMATS)
    if selection.media is None:
        render_empty_state(selection.empty_message)
        return
    media = selection.media
    media_format = selection.audio_format

    # ---- Audio Loading & Player Card ----
    with decoding_spinner():
        audio, sr = _load_audio_as_mono_16k(media)

    duration_sec = len(audio) / sr
    render_player_card(media, media_format, duration_sec, sr)

    # ---- Analysis Pipeline ----
    with tempfile.TemporaryDirectory() as td:
        slices = slice_audio(audio, sr, output_dir=Path(td))

        progress = AnalysisProgress()
        intervals = analyse_slices(slices, jj=_get_jabberjay(), on_progress=progress.update)

    progress.clear()

    # ---- Results & Verdict Banner ----
    agg = aggregate_score(intervals)
    verdict = global_verdict(agg)
    render_results(verdict, agg, duration_sec, intervals)


if __name__ == "__main__":
    main()