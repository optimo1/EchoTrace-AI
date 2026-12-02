"""EchoTrace AI – main section (presentation only).

Self-contained design module for everything below the landing hero: the audio
source picker, the player card, the analysis loading indicators and the
results display. Styled to match the hero section's clean typography and color palette.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, NamedTuple

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from classifier import Interval, Tier

TIER_COLORS = {
    Tier.LOW: "#2ecc71",
    Tier.MEDIUM: "#f1c40f",
    Tier.HIGH: "#e74c3c",
}

MAIN_CSS = """
<style>
.et-section {
    position: relative;
    isolation: isolate;
    overflow: hidden;
    width: 100vw;
    margin-left: calc(50% - 50vw);
    margin-right: calc(50% - 50vw);
    padding: 0rem 6rem 5rem 6rem;
    background-color: #f4f4fb;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    color: #1b2240;
}
.et-section__inner {
    max-width: 1200px;
    margin: 0 auto;
}
.et-section__title {
    font-family: Georgia, "Iowan Old Style", "Times New Roman", serif !important;
    font-size: 3.2rem !important;
    font-weight: 400 !important;
    line-height: 1.15 !important;
    letter-spacing: -0.02em !important;
    color: #1b2240 !important;
    margin-bottom: 1.2rem !important;
}
.et-section__subtitle {
    font-size: 1.15rem !important;
    line-height: 1.7 !important;
    color: #6f7891 !important;
    max-width: 52ch;
    margin-bottom: 3rem !important;
}

/* Style the radio button group into a sleek modern pill container */
div[data-testid="stRadio"] > div {
    background: #ffffff;
    padding: 0.3rem;
    border-radius: 999px;
    border: 1px solid rgba(27, 34, 64, 0.08);
    display: inline-flex;
    box-shadow: 0 10px 25px -10px rgba(27, 34, 64, 0.08);
    gap: 0;
    margin-bottom: 1.5rem;
}
div[data-testid="stRadio"] label {
    padding: 0.4rem 1.2rem;
    border-radius: 999px;
    font-weight: 500;
    color: #6f7891;
}

/* Style the file uploader drop zone to match the design language */
[data-testid="stFileUploader"] {
    background: #ffffff;
    border: 1.5px dashed rgba(63, 70, 224, 0.3);
    border-radius: 20px;
    padding: 1.5rem;
    box-shadow: 0 15px 35px -20px rgba(27, 34, 64, 0.1);
    transition: all 0.2s ease;
}
[data-testid="stFileUploader"]:hover {
    border-color: #3f46e0;
    background: #fafaff;
}

/* Style the audio input component */
[data-testid="stAudioInput"] {
    background: #ffffff;
    border: 1px solid rgba(27, 34, 64, 0.08);
    border-radius: 20px;
    padding: 1.5rem;
    box-shadow: 0 15px 35px -20px rgba(27, 34, 64, 0.1);
}

.et-info-box {
    background: rgba(63, 70, 224, 0.04);
    border: 1px dashed rgba(63, 70, 224, 0.25);
    border-radius: 20px;
    padding: 2.5rem;
    text-align: center;
    color: #6f7891;
    font-size: 1.1rem;
    font-weight: 500;
    margin-top: 2rem;
}

.stButton button, .stFormSubmitButton button {
    border-radius: 999px !important;
    background: linear-gradient(96deg, #2a2fa4 0%, #3f46e0 46%, #7d8ff7 100%) !important;
    color: #ffffff !important;
    font-weight: 500 !important;
    border: none !important;
    box-shadow: 0 10px 25px -8px rgba(68, 80, 231, 0.5) !important;
    transition: filter 0.2s ease !important;
}
.stButton button:hover {
    filter: brightness(1.06) !important;
}
@media (max-width: 900px) {
    .et-section { padding: 3rem 1.5rem; }
    .et-section__title { font-size: 2.4rem !important; }
}
</style>
"""


class SourceSelection(NamedTuple):
    media: Any | None
    audio_format: str
    empty_message: str


def render_source_selector(supported_formats: Sequence[str]) -> SourceSelection:
    st.markdown(MAIN_CSS, unsafe_allow_html=True)
    st.markdown('<div class="et-section"><div class="et-section__inner">', unsafe_allow_html=True)
    
    st.markdown('<h3 class="et-section__title">Choose your input.<br />Start the scan.</h3>', unsafe_allow_html=True)
    st.markdown('<p class="et-section__subtitle">Select how you want to provide your audio sample. Our engine will immediately decompose and analyze the temporal dynamics.</p>', unsafe_allow_html=True)
    
    source = st.radio(
        "Input source",
        ("Upload a file", "Record from microphone"),
        horizontal=True,
        label_visibility="collapsed",
    )

    if source == "Upload a file":
        media = st.file_uploader(
            "Upload audio file",
            type=supported_formats,
            help="Accepted formats: WAV, MP3, M4A, OGG",
            key="audio_upload",
        )
        media_format = f"audio/{Path(media.name).suffix.lstrip('.')}" if media else "audio/wav"
        empty_message = "Drag and drop an audio file above to begin deep-scan analysis."
    else:
        media = st.audio_input(
            "Record audio",
            help="Click the microphone to record your voice snippet.",
            key="audio_record",
        )
        media_format = "audio/wav"
        empty_message = "Record audio with your microphone to begin deep-scan analysis."

    return SourceSelection(media, media_format, empty_message)


def render_empty_state(message: str) -> None:
    st.markdown(f'<div class="et-info-box">{message}</div>', unsafe_allow_html=True)
    st.markdown('</div></div>', unsafe_allow_html=True)


@contextmanager
def decoding_spinner() -> Iterator[None]:
    with st.spinner("Decoding and normalizing audio stream…"):
        yield


def _clear_audio() -> None:
    for key in ("audio_upload", "audio_record"):
        st.session_state.pop(key, None)


def render_player_card(
    media: Any, audio_format: str, duration_sec: float, sample_rate: int
) -> None:
    st.markdown('<div style="margin: 2rem 0;">', unsafe_allow_html=True)
    col_player, col_meta, col_remove = st.columns(
        [0.6, 0.25, 0.15], vertical_alignment="center"
    )
    with col_player:
        st.audio(media, format=audio_format)
    with col_meta:
        st.markdown(
            f"<span style='color: #6f7891; font-size: 0.95rem;'>Duration:</span> <strong style='color: #1b2240;'>{duration_sec:.1f}s</strong><br>"
            f"<span style='color: #6f7891; font-size: 0.95rem;'>Sample Rate:</span> <strong style='color: #1b2240;'>{sample_rate} Hz</strong>",
            unsafe_allow_html=True,
        )
    with col_remove:
        st.button(
            "Remove",
            on_click=_clear_audio,
            use_container_width=True,
            help="Clear audio and analysis results",
        )
    st.markdown('</div>', unsafe_allow_html=True)


class AnalysisProgress:
    def __init__(self) -> None:
        self._bar = st.progress(0, text="Initializing artifact detector…")
        self._status = st.empty()

    def update(self, current: int, total: int) -> None:
        pct = current / total
        self._bar.progress(pct, text=f"Analyzing temporal chunks ({current}/{total})")
        self._status.caption(f"Processed slice {current} of {total}")

    def clear(self) -> None:
        self._bar.empty()
        self._status.empty()


def render_results(
    verdict: str, score: float, duration_sec: float, intervals: list[Interval]
) -> None:
    st.markdown(
        f'<div style="background: rgba(46, 204, 113, 0.08); border-left: 4px solid #2ecc71; padding: 1.2rem 1.5rem; margin: 2rem 0; color: #1b2240; font-size: 1.05rem; font-weight: 500;">'
        f'<strong>Verdict:</strong> {verdict} — Synthetic probability: <strong>{score * 100:.1f}%</strong>'
        f'</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<h3 class="et-section__title" style="font-size: 2.2rem !important; margin-top: 3rem !important;">Analysis Results</h3>', unsafe_allow_html=True)

    flag_count = sum(1 for iv in intervals if iv.tier != Tier.LOW)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Final Verdict", verdict)
    m2.metric("Synthetic Probability", f"{score * 100:.1f}%")
    m3.metric("Audio Duration", f"{duration_sec:.1f}s")
    m4.metric("Flagged Segments", f"{flag_count} / {len(intervals)}")

    st.markdown('<div style="margin-top: 3rem;">', unsafe_allow_html=True)
    st.markdown("<h4 style='font-family: Georgia, serif; font-size: 1.6rem; color: #1b2240; margin-bottom: 0.5rem;'>Evidence Map</h4>", unsafe_allow_html=True)
    st.markdown(
        "<p style='color: #6f7891; font-size: 1rem; margin-bottom: 1.5rem;'>Temporal breakdown of flagged synthetic artifacts across the audio timeline.</p>",
        unsafe_allow_html=True,
    )

    fig = _build_evidence_map(intervals, duration_sec)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    if intervals:
        flagged = sorted(
            [iv for iv in intervals if iv.tier != Tier.LOW],
            key=lambda iv: iv.score,
            reverse=True,
        )
        if flagged:
            st.markdown('<div style="margin-top: 2rem;">', unsafe_allow_html=True)
            with st.expander(
                f"View Flagged Intervals ({len(flagged)} segments detected)",
                expanded=False,
            ):
                df = pd.DataFrame(
                    [
                        {
                            "Start Time": _fmt(iv.start_sec),
                            "End Time": _fmt(iv.end_sec),
                            "Confidence Score": f"{iv.score:.1%}",
                            "Severity Tier": iv.tier.value.capitalize(),
                        }
                        for iv in flagged
                    ]
                )
                st.dataframe(df, use_container_width=True, hide_index=True)
            st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('</div></div>', unsafe_allow_html=True)


def _fmt(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m:02d}:{s:02d}"


def _build_evidence_map(
    intervals: list[Interval], total_duration: float
) -> go.Figure:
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
            title_font=dict(color="#1b2240"),
            tickfont=dict(color="#6f7891"),
        ),
        yaxis=dict(visible=False),
        height=120,
        margin=dict(l=0, r=0, t=10, b=30),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        barmode="overlay",
    )
    return fig