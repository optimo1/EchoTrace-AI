"""EchoTrace AI – landing hero section (presentation only).

Self-contained design module: markup, styling and the two artwork assets.
It contains no analysis logic and touches no audio, so it can be edited or
replaced without affecting the detector.

Assets are inlined as base64 data URIs so the artwork survives Streamlit's
HTML sanitising and works on any host without static file serving.
"""

from __future__ import annotations

import base64
from pathlib import Path

import streamlit as st

STATIC_DIR = Path(__file__).resolve().parent / "static"

HERO_CSS = """
<style>
/* Allow the app to expand fully, prevent horizontal scroll, and set global bg */
.stApp {
    overflow-x: hidden;
    background-color: #f4f4fb !important;
}

/* Place the landing hero at the very top of the app. */
[data-testid="stHeader"] {
    display: none;
}

[data-testid="stMain"],
.main {
    padding-top: 0 !important;
    background-color: #f4f4fb !important;
}

[data-testid="stMainBlockContainer"],
.block-container {
    padding-top: 0 !important;
    background-color: #f4f4fb !important;
    max-width: 100% !important;
}

.et-hero {
    position: relative;
    isolation: isolate;
    container-type: inline-size;
    overflow: hidden;
    /* Escape Streamlit's centered content container without changing its padding. */
    width: 100vw;
    margin-left: calc(50% - 50vw);
    margin-right: calc(50% - 50vw);
    margin-bottom: 0 !important;
    height: 100vh;
    min-height: 600px;
    background-color: #f4f4fb;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    display: flex;
    flex-direction: column;
    justify-content: center;
}
.et-hero__bg {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    object-fit: cover;
    object-position: center bottom;
    z-index: 0;
    pointer-events: none;
    user-select: none;
}
.et-hero__face {
    position: absolute;
    bottom: 0;
    right: 0;
    height: 95%;
    width: auto;
    z-index: 2;
    pointer-events: none;
    user-select: none;
    object-fit: contain;
    object-position: right bottom;
}
.et-hero__logo {
    position: absolute;
    top: 2.2rem;
    left: 2.5rem;
    z-index: 3;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 1.8rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    user-select: none;
}
.et-hero__logo-main {
    color: #1b2240;
}
@keyframes et-gradient-shift {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}
.et-hero__logo-gradient {
    background: linear-gradient(90deg, #3f46e0, #7d8ff7, #3f46e0);
    background-size: 200% auto;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    animation: et-gradient-shift 5s ease infinite;
}
.et-hero__content-wrapper {
    position: relative;
    z-index: 3;
    display: flex;
    align-items: center;
    flex: 1;
    padding: 0 6rem;
}
.et-hero__copy {
    position: relative;
    z-index: 3;
    max-width: 58%;
}
.et-hero__title {
    margin: 0;
    font-family: Georgia, "Iowan Old Style", "Times New Roman", serif !important;
    font-size: 5.6rem !important;
    font-weight: 400 !important;
    font-style: normal !important;
    line-height: 1.12 !important;
    letter-spacing: -0.025em !important;
    color: #1b2240 !important;
}
.et-hero__lede {
    margin: 2rem 0 0;
    max-width: 27ch;
    font-size: 1.45rem !important;
    font-weight: 600 !important;
    line-height: 1.75 !important;
    letter-spacing: -0.005em;
    color: #6f7891 !important;
}
.et-hero a.et-hero__cta,
.et-hero a.et-hero__cta:visited {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 210px;
    height: 58px;
    margin-top: 2.8rem;
    border-radius: 999px;
    background: linear-gradient(96deg, #2a2fa4 0%, #3f46e0 46%, #7d8ff7 100%) !important;
    box-shadow: 0 14px 30px -10px rgba(68, 80, 231, 0.6), inset 0 1px 0 rgba(255, 255, 255, 0.28);
    color: rgba(255, 255, 255, 0.94) !important;
    font-size: 1.25rem !important;
    font-weight: 500 !important;
    letter-spacing: 0.01em;
    text-decoration: none !important;
    white-space: nowrap;
}
.et-hero a.et-hero__cta:hover {
    color: #ffffff !important;
    filter: brightness(1.06);
}
#et-analyze {
    display: block;
    height: 0;
    scroll-margin-top: 0px;
}
@media (max-width: 900px) {
    .et-hero { height: auto; aspect-ratio: auto; min-height: 550px; justify-content: center; }
    .et-hero__logo { top: 1.5rem; left: 1.5rem; font-size: 1.4rem; }
    .et-hero__content-wrapper { padding: 2rem; }
    .et-hero__copy { max-width: 100%; }
    .et-hero__title { font-size: 3rem !important; }
    .et-hero__lede {
        font-size: 1.1rem !important;
        max-width: 100%;
        margin-top: 1.2rem;
        line-height: 1.6 !important;
    }
    .et-hero a.et-hero__cta,
    .et-hero a.et-hero__cta:visited {
        width: 180px;
        height: 50px;
        margin-top: 1.8rem;
        font-size: 1.1rem !important;
    }
    .et-hero__face { height: 60%; top: auto; bottom: 0; right: 0; opacity: 0.35; }
}
</style>
"""


def _svg_data_uri(file_name: str) -> str:
    path = STATIC_DIR / file_name
    if not path.is_file():
        return ""
    encoded = base64.b64encode(path.read_bytes()).decode("utf-8")
    return f"data:image/svg+xml;base64,{encoded}"


_PATTERN_URI = _svg_data_uri("hero_pattern.svg")
_FACE_URI = _svg_data_uri("hero_face.svg")

_BG_IMG = (
    f'<img class="et-hero__bg" src="{_PATTERN_URI}" alt="" aria-hidden="true" />'
    if _PATTERN_URI
    else ""
)
_FACE_IMG = (
    f'<img class="et-hero__face" src="{_FACE_URI}" alt="" aria-hidden="true" />'
    if _FACE_URI
    else ""
)

HERO_HTML = f"""
<div class="et-hero">
    {_BG_IMG}
    {_FACE_IMG}
    <div class="et-hero__logo">
        <span class="et-hero__logo-main">Echo</span><span class="et-hero__logo-gradient">Trace</span> <span class="et-hero__logo-main">AI</span>
    </div>
    <div class="et-hero__content-wrapper">
        <div class="et-hero__copy">
            <h1 class="et-hero__title">Same voice.<br />Different<br />origins.</h1>
            <p class="et-hero__lede">We analyse the smallest details in your audio to find out if it’s human or AI.</p>
            <a class="et-hero__cta" href="#et-analyze">Upload Audio</a>
        </div>
    </div>
</div>
"""


def render_hero() -> None:
    st.markdown(HERO_CSS + HERO_HTML, unsafe_allow_html=True)


def render_analyze_anchor() -> None:
    st.markdown('<span id="et-analyze"></span>', unsafe_allow_html=True)