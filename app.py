"""EchoTrace AI – Streamlit web interface.

Upload an audio file to detect synthetic speech artifacts and view
an interactive Evidence Map of flagged temporal segments.
"""

from __future__ import annotations

from pathlib import Path
import tempfile

import Jabberjay
from classifier import Interval, Tier, aggregate_score, analyse_slices, global_verdict
from hero import render_analyze_anchor, render_hero
import librosa
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from slicer import Slice, slice_audio
import soundfile as sf
import streamlit as st

SUPPORTED_FORMATS = ("wav", "mp3", "m4a", "ogg")
TARGET_SAMPLE_RATE = 16_000

TIER_COLORS = {
    Tier.LOW: "#2ecc71",
    Tier.MEDIUM: "#f1c40f",
    Tier.HIGH: "#e74c3c",
}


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


def _build_evidence_map(intervals: list[Interval], total_duration: float) -> go.Figure:
    """Create a Plotly timeline showing each interval as a coloured bar."""
    fig = go.Figure()

    for iv in intervals:
        fig.add_trace(go.Bar(
            x=[iv.end_sec - iv.start_sec],
            y=["Evidence Map"],
            base=iv.start_sec,
            orientation="h",
            marker_color=TIER_COLORS[iv.tier],
            hovertemplate=(
                f"<b>{_fmt(iv.start_sec)} – {_fmt(iv.end_sec)}</b><br>"
                f"Confidence: {iv.score:.1%}<br>"
                f"Tier: {iv.tier.value.capitalize()}"
                "<extra></extra>"
            ),
            showlegend=False,
        ))

    fig.update_layout(
        xaxis=dict(
            title="Time (seconds)",
            range=[0, total_duration],
            dtick=1.0,
        ),
        yaxis=dict(visible=False),
        height=120,
        margin=dict(l=0, r=0, t=10, b=30),
        plot_bgcolor="rgba(0,0,0,0)",
        barmode="overlay",
    )
    return fig


def _clear_audio() -> None:
    """Drop the loaded audio (upload or recording) so the analysis is removed."""
    for key in ("audio_upload", "audio_record"):
        st.session_state.pop(key, None)


def _fmt(seconds: float) -> str:
    """Format seconds as MM:SS."""
    m, s = divmod(int(seconds), 60)
    return f"{m:02d}:{s:02d}"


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
    st.markdown("### Select Audio Source")
    source = st.radio(
        "Input source",
        ("Upload a file", "Record from microphone"),
        horizontal=True,
        label_visibility="collapsed",
    )

    if source == "Upload a file":
        media = st.file_uploader(
            "Upload audio file",
            type=SUPPORTED_FORMATS,
            help="Accepted formats: WAV, MP3, M4A, OGG",
            key="audio_upload",
        )
        media_format = f"audio/{Path(media.name).suffix.lstrip('.')}" if media else "audio/wav"
        empty_msg = "Drag and drop an audio file above to begin deep-scan analysis."
    else:
        media = st.audio_input(
            "Record audio",
            help="Click the microphone to record your voice snippet.",
            key="audio_record",
        )
        media_format = "audio/wav"
        empty_msg = "Record audio with your microphone to begin deep-scan analysis."

    if media is None:
        st.info(empty_msg)
        return

    # ---- Audio Loading & Player Card ----
    with st.spinner("Decoding and normalizing audio stream…"):
        audio, sr = _load_audio_as_mono_16k(media)

    duration_sec = len(audio) / sr

    st.markdown("<br>", unsafe_allow_html=True)
    player_container = st.container(border=True)
    with player_container:
        col_player, col_meta, col_remove = st.columns([0.6, 0.25, 0.15], vertical_alignment="center")
        with col_player:
            st.audio(media, format=media_format)
        with col_meta:
            st.markdown(f"**Duration:** `{duration_sec:.1f}s`<br>**Sample Rate:** `{sr} Hz`", unsafe_allow_html=True)
        with col_remove:
            st.button(
                "Remove",
                on_click=_clear_audio,
                use_container_width=True,
                help="Clear audio and analysis results",
            )

    # ---- Analysis Pipeline ----
    st.markdown("<br>", unsafe_allow_html=True)
    with tempfile.TemporaryDirectory() as td:
        slices = slice_audio(audio, sr, output_dir=Path(td))

        progress_bar = st.progress(0, text="Initializing artifact detector…")
        status_text = st.empty()

        def _update_progress(current: int, total: int) -> None:
            pct = current / total
            progress_bar.progress(pct, text=f"Analyzing temporal chunks ({current}/{total})")
            status_text.caption(f"Processed slice {current} of {total}")

        intervals = analyse_slices(slices, jj=_get_jabberjay(), on_progress=_update_progress)

    progress_bar.empty()
    status_text.empty()

    # ---- Results & Verdict Banner ----
    agg = aggregate_score(intervals)
    verdict = global_verdict(agg)

    st.success(f"**Verdict:** {verdict}  —  Synthetic probability: {agg * 100:.1f}%")

    st.markdown("### Analysis Results")
    
    # Summary Metrics Grid
    flag_count = sum(1 for iv in intervals if iv.tier != Tier.LOW)
    
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Final Verdict", verdict)
    m2.metric("Synthetic Probability", f"{agg * 100:.1f}%")
    m3.metric("Audio Duration", f"{duration_sec:.1f}s")
    m4.metric("Flagged Segments", f"{flag_count} / {len(intervals)}")

    st.markdown("<br>", unsafe_allow_html=True)

    # ---- Evidence Map Section ----
    st.subheader("Evidence Map")
    st.caption("Temporal breakdown of flagged synthetic artifacts across the audio timeline.")
    
    fig = _build_evidence_map(intervals, duration_sec)
    st.plotly_chart(fig, use_container_width=True)

    # ---- Detailed Flagged Intervals Table ----
    if intervals:
        flagged = sorted(
            [iv for iv in intervals if iv.tier != Tier.LOW],
            key=lambda iv: iv.score,
            reverse=True,
        )
        if flagged:
            with st.expander(f"View Flagged Intervals ({len(flagged)} segments detected)", expanded=False):
                df = pd.DataFrame([
                    {
                        "Start Time": _fmt(iv.start_sec),
                        "End Time": _fmt(iv.end_sec),
                        "Confidence Score": f"{iv.score:.1%}",
                        "Severity Tier": iv.tier.value.capitalize(),
                    }
                    for iv in flagged
                ])
                st.dataframe(df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()