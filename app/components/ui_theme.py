"""Shared design system and reusable UI helpers for DeliveryIQ.

Crisp white editorial analytics system:
- Canvas:     #FFFFFF (pure white primary canvas)
- Bands:      #F5F7FA (soft cool neutral utility strips & subtle surfaces)
- Borders:    #E2E8F0 (hairline dividers), #CBD5E1 (interactive focus)
- Accent:     #3730A3 (deep indigo — distinct from RouteCast teal and generic blue)
- Typography: #172033 (midnight slate primary), #475569 (body), #64748B (muted)
- Semantic:   #15803D (low/on-time), #B45309 (medium/caution), #B91C1C (high/late)
- Fonts:      Space Grotesk (display/KPI numerals), Inter (UI/body), IBM Plex Mono (codes)

All HTML builders are pure functions that escape inserted strings so they
remain safe and unit-testable without Streamlit.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from html import escape
from pathlib import Path
from typing import Any

import plotly.graph_objects as go
import streamlit as st

_LOGO_PATH = Path(__file__).resolve().parent.parent / "assets" / "logo.svg"

# ---------------------------------------------------------------------------
# Design tokens
# ---------------------------------------------------------------------------
BG_APP = "#FFFFFF"
BG_SURFACE = "#F5F7FA"
BG_ELEVATED = "#EEF2F6"
CARD_BORDER = "#E2E8F0"
BORDER_STRONG = "#CBD5E1"
PAPER = BG_APP

# Primary accent & semantic palette
ACCENT = "#3730A3"
ACCENT_HOVER = "#312E81"
NAVY = "#172033"
TEAL = ACCENT  # module-level compatibility alias for primary DeliveryIQ accent
GOLD = "#475569"  # neutral slate alias for reference lines
AMBER = "#B45309"
RED = "#B91C1C"
GREEN = "#15803D"
INK = "#172033"
TEXT_SECONDARY = "#475569"
SLATE = "#64748B"
GRID = "#EEF2F6"

FONT_BODY = "Inter, system-ui, -apple-system, sans-serif"
FONT_DISPLAY = "Space Grotesk, Inter, system-ui, sans-serif"
FONT_MONO = "IBM Plex Mono, ui-monospace, monospace"

# tone -> (text color, soft fill, subtle border)
TONES: dict[str, tuple[str, str, str]] = {
    "problem": (RED, "#FEF2F2", "#FECACA"),
    "caution": (AMBER, "#FFFBEB", "#FDE68A"),
    "good": (GREEN, "#F0FDF4", "#BBF7D0"),
    "neutral": (ACCENT, "#EEF2FF", "#C7D2FE"),
    "gold": (TEXT_SECONDARY, "#F5F7FA", CARD_BORDER),
}


def tone_colors(tone: str) -> tuple[str, str, str]:
    """Return (text, subtle background, border) colors for a tone."""
    return TONES.get(tone, TONES["neutral"])


def tone_for_probability(probability: float) -> str:
    """Map a late probability to a tone using consistent risk boundaries."""
    if probability >= 0.70:
        return "problem"
    if probability >= 0.40:
        return "caution"
    return "good"


def tone_for_category(category: str) -> str:
    """Map a risk category label to its semantic tone."""
    lower = category.lower()
    if "critical" in lower or "high" in lower:
        return "problem"
    if "medium" in lower:
        return "caution"
    if "low" in lower:
        return "good"
    return "neutral"


def _e(text: object) -> str:
    return escape(str(text), quote=True)


def _load_logo_svg() -> str:
    if _LOGO_PATH.exists():
        return _LOGO_PATH.read_text(encoding="utf-8").strip()
    return (
        '<svg width="30" height="30" viewBox="0 0 32 32" fill="none" '
        'xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
        '<rect width="32" height="32" rx="8" fill="#172033"/>'
        '<path d="M7 22L13 16L17 20L25 10" stroke="#FFFFFF" stroke-width="2.4" '
        'stroke-linecap="round" stroke-linejoin="round"/>'
        '<circle cx="25" cy="10" r="2.6" fill="#A5B4FC"/>'
        "</svg>"
    )


# ---------------------------------------------------------------------------
# CSS — white editorial web-app shell with horizontal top navigation
# ---------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500&display=swap');

:root {
  --bg: #ffffff;
  --band: #f5f7fa;
  --elevated: #eef2f6;
  --line: #e2e8f0;
  --line-strong: #cbd5e1;
  --accent: #3730a3;
  --accent-hover: #312e81;
  --accent-soft: #eef2ff;
  --ink: #172033;
  --text-2: #475569;
  --muted: #64748b;
  --red: #b91c1c;
  --amber: #b45309;
  --green: #15803d;
}

.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
  background: var(--bg);
  color: var(--ink);
}

/* Hide Streamlit's default empty sidebar chrome — primary nav lives in the top bar */
[data-testid="stSidebar"],
[data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"] {
  display: none !important;
}

/* Minimal top utility bar */
[data-testid="stHeader"] {
  background: rgba(255, 255, 255, 0.96);
  backdrop-filter: blur(6px);
  height: 2.6rem;
  border-bottom: none;
}

html, body, p, li, label, .stMarkdown, [data-testid="stWidgetLabel"] {
  font-family: 'Inter', system-ui, -apple-system, sans-serif;
  color: var(--text-2);
  font-size: 14px;
  line-height: 1.6;
}

h1, h2, h3, h4, h5 {
  font-family: 'Inter', system-ui, -apple-system, sans-serif !important;
  letter-spacing: -0.02em;
  color: var(--ink) !important;
  font-weight: 600 !important;
}

h2 {
  font-size: 19px !important;
  margin-top: 2rem !important;
  margin-bottom: 0.5rem !important;
}

h3 {
  font-size: 15px !important;
  margin-top: 1.15rem !important;
  margin-bottom: 0.3rem !important;
}

/* Wide centered web-app container */
.block-container,
[data-testid="stMainBlockContainer"] {
  padding-top: 2.75rem !important;
  padding-bottom: 4rem !important;
  padding-left: 2.5rem !important;
  padding-right: 2.5rem !important;
  max-width: 1260px;
}

/* ---- Top Navigation Shell ---- */
.diq-topbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  padding: 6px 0 12px 0;
}
.diq-topbar-left {
  display: flex;
  align-items: center;
  gap: 11px;
}
.diq-topbar-logo {
  display: flex;
  align-items: center;
  flex-shrink: 0;
}
.diq-topbar-name {
  font: 700 18.5px/1.1 'Space Grotesk', system-ui, sans-serif;
  letter-spacing: -0.03em;
  color: var(--ink);
}
.diq-topbar-tag {
  font: 400 12.5px/1.2 'Inter', system-ui, sans-serif;
  color: var(--muted);
  border-left: 1px solid var(--line);
  padding-left: 11px;
}
.diq-topbar-meta {
  font: 500 11.5px 'IBM Plex Mono', monospace;
  color: var(--muted);
  background: var(--band);
  border: 1px solid var(--line);
  border-radius: 4px;
  padding: 3px 9px;
  white-space: nowrap;
}

/* Horizontal underline navigation powered by accessible st.radio */
div[class*="st-key-diq_page"] {
  width: 100%;
  border-bottom: 1px solid var(--line);
  margin-bottom: 18px;
  padding-bottom: 0;
}
div[class*="st-key-diq_page"] [role="radiogroup"] {
  display: flex !important;
  flex-direction: row !important;
  flex-wrap: wrap !important;
  gap: 0 24px !important;
  width: 100% !important;
}
div[class*="st-key-diq_page"] [role="radiogroup"] label {
  background: transparent !important;
  border: none !important;
  border-bottom: 2px solid transparent !important;
  border-radius: 0 !important;
  padding: 8px 0 11px 0 !important;
  margin: 0 !important;
  cursor: pointer;
  gap: 0 !important;
  transition: color 120ms ease, border-color 120ms ease;
}
/* Keep sr-only radio input accessible and hide ONLY the visual circle bullet */
div[class*="st-key-diq_page"] [role="radiogroup"] label[data-testid="stRadioOption"] > div > div:not([data-testid="stMarkdownContainer"]),
div[class*="st-key-diq_page"] [role="radiogroup"] label > div > div:first-child:not([data-testid="stMarkdownContainer"]) {
  display: none !important;
}
div[class*="st-key-diq_page"] [role="radiogroup"] label > div {
  gap: 0 !important;
}
div[class*="st-key-diq_page"] [role="radiogroup"] label p {
  font-family: 'Inter', system-ui, sans-serif !important;
  font-size: 13.5px !important;
  font-weight: 500 !important;
  color: var(--muted) !important;
  margin: 0 !important;
  white-space: nowrap;
}
div[class*="st-key-diq_page"] [role="radiogroup"] label:hover p {
  color: var(--ink) !important;
}
div[class*="st-key-diq_page"] [role="radiogroup"] label[data-testid="stRadioOption"][data-selected="true"],
div[class*="st-key-diq_page"] [role="radiogroup"] label:has(input:checked) {
  border-bottom: 2px solid var(--accent) !important;
}
div[class*="st-key-diq_page"] [role="radiogroup"] label[data-testid="stRadioOption"][data-selected="true"] p,
div[class*="st-key-diq_page"] [role="radiogroup"] label:has(input:checked) p {
  color: var(--accent) !important;
  font-weight: 600 !important;
}

/* Inline global controls band (analytical pages) */
div[class*="st-key-diq_controls_bar"] {
  background: var(--band);
  border: 1px solid var(--line);
  border-radius: 6px;
  padding: 10px 16px 8px 16px;
  margin: -4px 0 22px 0;
}
div[class*="st-key-diq_controls_bar"] [data-testid="stWidgetLabel"] p {
  font-size: 11.5px !important;
  font-weight: 600 !important;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--muted) !important;
  margin-bottom: 2px;
}
div[class*="st-key-diq_scope_radio"] [role="radiogroup"] {
  gap: 14px !important;
}
div[class*="st-key-diq_scope_radio"] label p {
  font-size: 13px !important;
  color: var(--ink) !important;
  white-space: nowrap;
}

/* Page header — editorial, hairline-ruled, no box */
.ld-header {
  padding: 6px 0 18px 0;
  margin: 0 0 22px 0;
  border-bottom: 1px solid var(--line);
}
.ld-eyebrow {
  font: 600 11px 'IBM Plex Mono', monospace;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: var(--accent);
  margin-bottom: 7px;
}
.ld-headline {
  font: 700 30px/1.16 'Space Grotesk', 'Inter', system-ui, sans-serif;
  letter-spacing: -0.03em;
  color: var(--ink);
  margin: 0 0 8px 0;
}
.ld-summary {
  font-size: 15px;
  line-height: 1.55;
  color: var(--text-2);
  max-width: 780px;
  margin: 0;
}
.ld-chips { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; }
.ld-chip {
  font: 500 11.5px 'IBM Plex Mono', monospace;
  color: var(--text-2);
  background: var(--band);
  border: 1px solid var(--line);
  border-radius: 4px;
  padding: 2px 8px;
}

/* Editorial Hero (Project Guide) */
.diq-hero {
  display: grid;
  grid-template-columns: minmax(0, 1.75fr) minmax(240px, 1fr);
  gap: 36px;
  align-items: start;
  padding: 16px 0 28px 0;
  border-bottom: 1px solid var(--line);
  margin-bottom: 8px;
}
.diq-hero-title {
  font: 700 38px/1.1 'Space Grotesk', 'Inter', system-ui, sans-serif;
  letter-spacing: -0.035em;
  color: var(--ink);
  margin: 0 0 12px 0;
}
.diq-hero-lead {
  font-size: 16.5px;
  line-height: 1.58;
  color: var(--text-2);
  margin: 0;
  max-width: 640px;
}
.diq-fact-rail {
  border-left: 2px solid var(--ink);
  padding: 2px 0 2px 20px;
  display: grid;
  gap: 14px;
}
.diq-fact-label {
  font: 500 11px 'IBM Plex Mono', monospace;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--muted);
}
.diq-fact-val {
  font: 600 18px/1.25 'Space Grotesk', system-ui, sans-serif;
  color: var(--ink);
  margin-top: 2px;
}

/* Editorial section heading */
.diq-sec-head {
  margin: 22px 0 10px 0;
  padding-bottom: 8px;
  border-bottom: 1px solid var(--line);
}
.diq-sec-title {
  font: 600 16px/1.3 'Inter', system-ui, sans-serif;
  color: var(--ink);
  letter-spacing: -0.015em;
}
.diq-sec-sub {
  font-size: 13px;
  color: var(--muted);
  margin-top: 2px;
}

/* Soft neutral alternating editorial band */
.diq-band {
  background: var(--band);
  border-top: 1px solid var(--line);
  border-bottom: 1px solid var(--line);
  padding: 18px 22px;
  margin: 14px 0 18px 0;
}

/* Horizontal numbered workflow grid (Project Guide) */
.diq-flow-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 16px 22px;
  margin: 14px 0 10px 0;
}
.diq-flow-item {
  border-top: 2px solid var(--ink);
  padding-top: 10px;
}
.diq-flow-num {
  font: 600 11px 'IBM Plex Mono', monospace;
  color: var(--accent);
  letter-spacing: 0.05em;
  margin-bottom: 4px;
}
.diq-flow-item strong {
  display: block;
  font-size: 14px;
  color: var(--ink);
  margin-bottom: 3px;
}
.diq-flow-item span {
  display: block;
  font-size: 13px;
  line-height: 1.5;
  color: var(--muted);
}

/* Horizontal step tracker (Batch Risk Analysis) */
.diq-stepper {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 0;
  border: 1px solid var(--line);
  border-radius: 6px;
  overflow: hidden;
  margin: 4px 0 22px 0;
}
.diq-step {
  padding: 12px 16px;
  background: var(--band);
  border-right: 1px solid var(--line);
}
.diq-step:last-child { border-right: none; }
.diq-step.active {
  background: #FFFFFF;
  border-top: 2px solid var(--accent);
}
.diq-step-k {
  font: 600 10.5px 'IBM Plex Mono', monospace;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--accent);
}
.diq-step-v {
  font: 600 13.5px/1.3 'Inter', sans-serif;
  color: var(--ink);
  margin-top: 2px;
}

/* Open hairline-divided KPI strip (replaces boxed KPI tiles on key views) */
.diq-kpis {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
  border-top: 1px solid var(--line);
  border-bottom: 1px solid var(--line);
  margin: 6px 0 24px 0;
  background: #FFFFFF;
}
.diq-kpi {
  padding: 16px 20px 15px 0;
  margin-right: 20px;
  border-right: 1px solid var(--line);
}
.diq-kpi:last-child {
  border-right: none;
  margin-right: 0;
  padding-right: 0;
}
.diq-kpi-label {
  font: 500 11.5px 'Inter', sans-serif;
  color: var(--muted);
}
.diq-kpi-num {
  font: 700 28px/1.18 'Space Grotesk', 'Inter', system-ui, sans-serif;
  letter-spacing: -0.025em;
  color: var(--tone, var(--ink));
  margin-top: 4px;
}
.diq-kpi-sub {
  font: 400 12px 'Inter', sans-serif;
  color: var(--muted);
  margin-top: 3px;
}

/* Tooltip */
.ld-i {
  display: inline-flex; align-items: center; justify-content: center;
  width: 14px; height: 14px; margin-left: 5px; border-radius: 50%;
  border: 1px solid var(--line-strong); color: var(--muted);
  font: 600 9px 'Inter', sans-serif;
  cursor: help; position: relative; vertical-align: middle;
}
.ld-i:hover { border-color: var(--ink); color: var(--ink); }
.ld-i:hover::after {
  content: attr(data-def); position: absolute; left: 0; top: 1.8em; z-index: 90;
  background: var(--ink); color: #F8FAFC; font: 400 12px/1.45 'Inter', sans-serif;
  width: 260px; padding: 9px 11px; border-radius: 5px;
  white-space: normal; text-align: left;
  box-shadow: 0 8px 24px rgba(23, 32, 51, 0.22);
}

/* Editorial verdict band — crisp 3px left accent rule on soft neutral fill */
.ld-bl {
  background: var(--band);
  border-top: 1px solid var(--line);
  border-right: 1px solid var(--line);
  border-bottom: 1px solid var(--line);
  border-left: 3px solid var(--rule, var(--accent));
  border-radius: 0 6px 6px 0;
  padding: 16px 20px 14px;
  margin: 6px 0 20px;
}
.ld-bl-label {
  font: 600 10.5px 'IBM Plex Mono', monospace;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: var(--muted);
}
.ld-bl-q {
  font: 600 16px/1.35 'Inter', system-ui, sans-serif;
  margin: 3px 0 8px;
  color: var(--ink);
}
.ld-verdict {
  display: inline-block;
  font: 600 12px 'Inter', sans-serif;
  padding: 2px 9px;
  border-radius: 4px;
  margin-bottom: 8px;
  color: var(--tone);
  background: var(--soft-bg);
}
.ld-verdict.small {
  font-size: 11.5px;
  padding: 2px 8px;
  margin: 2px 0 0;
}
.ld-bl p {
  margin: 0 0 5px;
  font-size: 13.5px;
  line-height: 1.55;
  color: var(--text-2);
  max-width: 840px;
}
.ld-bl-foot {
  display: flex; flex-wrap: wrap; gap: 10px 30px;
  margin-top: 12px; padding-top: 10px;
  border-top: 1px solid var(--line);
}
.ld-bl-foot .lab {
  font: 500 11px 'IBM Plex Mono', monospace;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--muted);
  display: block;
  margin-bottom: 2px;
}
.ld-bl-foot .val { font-size: 13px; color: var(--ink); font-weight: 500; }

/* Card / section heading */
.ld-card-head { margin: 0 0 10px; }
.ld-card-title {
  font: 600 14.5px 'Inter', system-ui, sans-serif;
  color: var(--ink);
  letter-spacing: -0.01em;
}
.ld-takeaway {
  font-size: 12.5px;
  color: var(--muted);
  margin: 2px 0 0;
  line-height: 1.45;
}

/* Subtle bordered container (used selectively, NOT everywhere) */
[data-testid="stVerticalBlockBorderWrapper"] {
  background: #FFFFFF !important;
  border: 1px solid var(--line) !important;
  border-radius: 6px !important;
  padding: 14px 18px;
  box-shadow: none !important;
  overflow: visible;
}

/* Compact secondary stat tiles (used inside expanders/cohort panels) */
.ld-tiles {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  gap: 0;
  border-top: 1px solid var(--line);
  border-bottom: 1px solid var(--line);
  margin: 8px 0 18px;
}
.ld-tile {
  padding: 13px 16px 12px 0;
  margin-right: 16px;
  border-right: 1px solid var(--line);
  background: transparent;
}
.ld-tile:last-child { border-right: none; margin-right: 0; padding-right: 0; }
.ld-tile .lab {
  font: 500 11.5px 'Inter', sans-serif;
  color: var(--muted);
}
.ld-tile .num {
  font: 700 22px/1.2 'Space Grotesk', 'Inter', system-ui, sans-serif;
  margin-top: 3px;
  color: var(--tone, var(--ink));
  letter-spacing: -0.02em;
}
.ld-tile .sub {
  font: 400 11.5px 'Inter', sans-serif;
  color: var(--muted);
  margin-top: 2px;
}
.ld-tiles.small .num { font-size: 18px; }
.ld-tiles.stack { grid-template-columns: 1fr; gap: 6px; border: none; }
.ld-tiles.stack .ld-tile { border-right: none; border-bottom: 1px solid var(--line); margin-right: 0; }
.ld-tiles.four { grid-template-columns: repeat(4, minmax(0, 1fr)); }
.ld-tiles.five { grid-template-columns: repeat(5, minmax(0, 1fr)); }

/* Empty state panel (Risk Predictor before submission) */
.diq-empty {
  background: var(--band);
  border: 1px dashed var(--line-strong);
  border-radius: 6px;
  padding: 36px 28px;
  text-align: left;
  margin-top: 8px;
}
.diq-empty-title {
  font: 600 15.5px 'Inter', sans-serif;
  color: var(--ink);
  margin-bottom: 6px;
}
.diq-empty p {
  font-size: 13.5px;
  color: var(--muted);
  margin: 0 0 10px 0;
  max-width: 440px;
}
.diq-empty ul {
  margin: 8px 0 0 18px;
  padding: 0;
  font-size: 13px;
  color: var(--text-2);
}

/* Source strip — quiet hairline note */
.ld-source {
  font-size: 12.5px;
  color: var(--text-2);
  background: var(--band);
  border-left: 2px solid var(--accent);
  padding: 8px 12px;
  margin: 4px 0 18px;
}
.ld-source.warn {
  background: #FFFBEB;
  border-left-color: var(--amber);
  color: #78350F;
}

.ld-side-title {
  font: 600 10.5px 'IBM Plex Mono', monospace;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: var(--muted);
  margin: 8px 0 6px;
}

/* Buttons */
.stButton > button[kind="primary"] {
  background: var(--accent);
  border-color: var(--accent);
  color: #FFFFFF;
  font-weight: 500;
  border-radius: 5px;
  padding: 0.45rem 1.15rem;
}
.stButton > button[kind="primary"]:hover {
  background: var(--accent-hover);
  border-color: var(--accent-hover);
  color: #FFFFFF;
}
.stButton > button[kind="secondary"],
.stDownloadButton > button {
  background: #FFFFFF;
  border-color: var(--line-strong);
  color: var(--ink);
  border-radius: 5px;
  font-weight: 500;
}
.stButton > button[kind="secondary"]:hover,
.stDownloadButton > button:hover {
  border-color: var(--accent);
  color: var(--accent);
  background: var(--accent-soft);
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
  gap: 20px;
  border-bottom: 1px solid var(--line);
  margin-bottom: 14px;
}
.stTabs [data-baseweb="tab"] {
  padding: 8px 2px 10px 2px;
  font-family: 'Inter', sans-serif;
  font-size: 13.5px;
  font-weight: 500;
  color: var(--muted);
}
.stTabs [aria-selected="true"] { color: var(--accent); font-weight: 600; }
.stTabs [data-baseweb="tab-highlight"] { background-color: var(--accent); height: 2px; }

/* Tables, inputs & expanders */
[data-testid="stDataFrame"] {
  border: 1px solid var(--line);
  border-radius: 5px;
  overflow: hidden;
  background: #FFFFFF;
}
[data-testid="stExpander"] {
  background: #FFFFFF;
  border: 1px solid var(--line);
  border-radius: 5px;
}
[data-testid="stFileUploader"] section {
  background: var(--band);
  border: 1px dashed var(--line-strong);
  border-radius: 6px;
}

.stMarkdown table {
  border-collapse: collapse;
  width: 100%;
  margin: 10px 0 18px;
  font-size: 13.5px;
  border-top: 1px solid var(--line);
  border-bottom: 1px solid var(--line);
}
.stMarkdown th {
  text-align: left;
  color: var(--ink);
  background: var(--band);
  font-weight: 600;
  border-bottom: 1px solid var(--line);
  padding: 9px 12px;
}
.stMarkdown td {
  color: var(--text-2);
  border-bottom: 1px solid var(--line);
  padding: 9px 12px;
  vertical-align: top;
}
.stMarkdown tr:last-child td { border-bottom: none; }

.js-plotly-plot, .plot-container { max-width: 100% !important; }
.ov-head { min-height: 3.6em; }
.ov-foot { font-size: 12px; color: var(--muted); margin: 16px 0 0; }
[data-testid="stSelectbox"] label p { font-size: 12px; font-weight: 500; color: var(--muted); }

hr { border-color: var(--line) !important; margin: 1.4rem 0 !important; }

.author-foot {
  margin-top: 40px;
  padding-top: 16px;
  border-top: 1px solid var(--line);
  font: 400 12px/1.6 'Inter', system-ui, sans-serif;
  color: var(--muted);
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  gap: 8px;
}

/* ---- Responsive ---- */
@media (max-width: 1024px) {
  .diq-hero { grid-template-columns: 1fr; gap: 20px; }
  .diq-fact-rail { grid-template-columns: repeat(2, minmax(0, 1fr)); border-left: none; border-top: 2px solid var(--ink); padding: 14px 0 0 0; }
  .diq-flow-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .ld-tiles.five, .ld-tiles.four { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .ld-tile:nth-child(2n) { border-right: none; }
  .ov-head { min-height: 0; }
}
@media (max-width: 720px) {
  .block-container,
  [data-testid="stMainBlockContainer"] {
    padding-top: 2.6rem !important;
    padding-left: 1rem !important;
    padding-right: 1rem !important;
  }
  .diq-topbar { flex-wrap: wrap; gap: 8px; }
  .diq-topbar-tag { display: none; }
  .diq-hero-title { font-size: 29px; }
  .ld-headline { font-size: 23px; }
  .diq-flow-grid { grid-template-columns: 1fr; }
  .diq-stepper { grid-template-columns: 1fr; }
  .diq-step { border-right: none; border-bottom: 1px solid var(--line); }
  .diq-step:last-child { border-bottom: none; }
  .diq-kpis { grid-template-columns: 1fr 1fr; }
  .diq-kpi { border-right: none; border-bottom: 1px solid var(--line); margin-right: 0; padding: 12px 10px 12px 0; }
  .stMarkdown table {
    display: block;
    overflow-x: auto;
    -webkit-overflow-scrolling: touch;
    max-width: 100%;
  }
  .stMarkdown td, .stMarkdown th {
    padding: 7px 9px;
    font-size: 12.5px;
    overflow-wrap: anywhere;
  }
  div[class*="st-key-diq_page"] [role="radiogroup"] { gap: 0 14px !important; }
}
</style>
"""


def brand_mark() -> str:
    """Return clean top-bar DeliveryIQ brand block with geometric SVG logo."""
    svg = _load_logo_svg()
    return (
        '<div class="diq-topbar">'
        '<div class="diq-topbar-left">'
        f'<div class="diq-topbar-logo">{svg}</div>'
        '<span class="diq-topbar-name">DeliveryIQ</span>'
        '<span class="diq-topbar-tag">Intelligent E-Commerce Delivery Risk Analytics</span>'
        "</div>"
        '<div class="diq-topbar-meta">DataCo · 65,752 orders</div>'
        "</div>"
    )


def info(text: str) -> str:
    """Return a small circled i that shows text on hover."""
    return f'<span class="ld-i" data-def="{_e(text)}">i</span>'


def chip(label: str, tip: str | None = None) -> str:
    """Return one subtle mono chip, with an optional hover tooltip."""
    tip_html = info(tip) if tip else ""
    return f'<span class="ld-chip">{_e(label)}{tip_html}</span>'


def header(
    eyebrow: str,
    headline: str,
    summary: str,
    chips: Sequence[tuple[str, str | None]] = (),
) -> str:
    """Return the editorial page header."""
    chips_html = "".join(chip(label, tip) for label, tip in chips)
    chips_block = f'<div class="ld-chips">{chips_html}</div>' if chips_html else ""
    eyebrow_block = f'<div class="ld-eyebrow">{_e(eyebrow)}</div>' if eyebrow else ""
    return (
        '<div class="ld-header">'
        f"{eyebrow_block}"
        f'<div class="ld-headline">{_e(headline)}</div>'
        f'<p class="ld-summary">{_e(summary)}</p>'
        f"{chips_block}</div>"
    )


def section_title(title: str, subtitle: str | None = None) -> str:
    """Return a hairline-ruled editorial section heading."""
    sub = f'<div class="diq-sec-sub">{_e(subtitle)}</div>' if subtitle else ""
    return (
        '<div class="diq-sec-head">'
        f'<div class="diq-sec-title">{_e(title)}</div>{sub}</div>'
    )


def kpi_strip(items: Sequence[tuple[str, str, str | None, str]]) -> str:
    """Render an open hairline-divided KPI strip: (label, value, sub, tone)."""
    parts: list[str] = []
    for label, value, sub, tone in items:
        color = tone_colors(tone)[0] if tone in ("problem", "caution", "good") else INK
        sub_html = f'<div class="diq-kpi-sub">{_e(sub)}</div>' if sub else ""
        parts.append(
            f'<div class="diq-kpi" style="--tone:{color}">'
            f'<div class="diq-kpi-label">{_e(label)}</div>'
            f'<div class="diq-kpi-num">{_e(value)}</div>'
            f"{sub_html}</div>"
        )
    return f'<div class="diq-kpis">{"".join(parts)}</div>'


def workflow_grid(steps: Sequence[tuple[str, str, str]]) -> str:
    """Render a responsive horizontal workflow grid: (number, title, body)."""
    items = "".join(
        f'<div class="diq-flow-item">'
        f'<div class="diq-flow-num">{_e(num)}</div>'
        f"<strong>{_e(title)}</strong>"
        f"<span>{_e(desc)}</span></div>"
        for num, title, desc in steps
    )
    return f'<div class="diq-flow-grid">{items}</div>'


def step_tracker(steps: Sequence[tuple[str, str, bool]]) -> str:
    """Render a 3-step horizontal workflow bar: (step_label, title, active)."""
    items = "".join(
        f'<div class="diq-step{" active" if active else ""}">'
        f'<div class="diq-step-k">{_e(k)}</div>'
        f'<div class="diq-step-v">{_e(v)}</div></div>'
        for k, v, active in steps
    )
    return f'<div class="diq-stepper">{items}</div>'


def empty_state(title: str, body: str, bullets: Sequence[str] = ()) -> str:
    """Render a clean dashed neutral empty-state panel."""
    li_html = "".join(f"<li>{_e(b)}</li>" for b in bullets)
    ul_block = f"<ul>{li_html}</ul>" if li_html else ""
    return (
        '<div class="diq-empty">'
        f'<div class="diq-empty-title">{_e(title)}</div>'
        f"<p>{_e(body)}</p>{ul_block}</div>"
    )


def bottom_line(
    question: str,
    answer: str,
    tone: str,
    sentences: Sequence[str],
    act: str | None = None,
    confidence: str | None = None,
    confidence_why: str | None = None,
    would_change: str | None = None,
) -> str:
    """Return an editorial verdict band with a crisp 3px semantic left rule."""
    text, soft, _ = tone_colors(tone)
    paragraphs = "".join(f"<p>{_e(s)}</p>" for s in sentences)
    foot_parts: list[str] = []
    if act:
        foot_parts.append(
            f'<div class="act"><span class="lab">Recommended action</span>'
            f'<span class="val">{_e(act)}</span></div>'
        )
    if confidence:
        why = info(confidence_why) if confidence_why else ""
        foot_parts.append(
            f'<div><span class="lab">Confidence</span>'
            f'<span class="val">{_e(confidence)}{why}</span></div>'
        )
    if would_change:
        foot_parts.append(
            f'<div><span class="lab">What would change this</span>'
            f'<span class="val">{_e(would_change)}</span></div>'
        )
    foot = f'<div class="ld-bl-foot">{"".join(foot_parts)}</div>' if foot_parts else ""
    return (
        f'<div class="ld-bl" style="--rule:{text}">'
        '<div class="ld-bl-label">Summary</div>'
        f'<div class="ld-bl-q">{_e(question)}</div>'
        f'<div class="ld-verdict" style="--tone:{text};--soft-bg:{soft}">{_e(answer)}</div>'
        f"{paragraphs}{foot}</div>"
    )


def card_heading(
    title: str, takeaway: str | None = None, tip: str | None = None
) -> str:
    """Return a clean section/chart heading with optional takeaway and tooltip."""
    tip_html = info(tip) if tip else ""
    take = f'<div class="ld-takeaway">{_e(takeaway)}</div>' if takeaway else ""
    return (
        '<div class="ld-card-head">'
        f'<div class="ld-card-title">{_e(title)}{tip_html}</div>{take}</div>'
    )


def tile(
    label: str,
    value: str,
    tone: str = "neutral",
    sub: str | None = None,
    tip: str | None = None,
) -> str:
    """Return one hairline-divided stat cell; neutral values stay primary ink."""
    color = tone_colors(tone)[0] if tone in ("problem", "caution", "good") else INK
    sub_html = f'<div class="sub">{_e(sub)}</div>' if sub else ""
    tip_html = info(tip) if tip else ""
    return (
        f'<div class="ld-tile" style="--tone:{color}">'
        f'<div class="lab">{_e(label)}{tip_html}</div>'
        f'<div class="num">{_e(value)}</div>{sub_html}</div>'
    )


def tiles(items: Sequence[str], variant: str = "") -> str:
    """Wrap stat cells in a clean hairline-divided responsive row."""
    return f'<div class="ld-tiles {_e(variant)}">{"".join(items)}</div>'


def tag(text: str, tone: str = "neutral") -> str:
    """Return a small semantic status label."""
    color, soft, _ = tone_colors(tone)
    return (
        f'<span class="ld-verdict small" style="--tone:{color};--soft-bg:{soft}">'
        f"{_e(text)}</span>"
    )


def source_note(text: str, warn: bool = False) -> str:
    """Return a quiet left-accented data-source note."""
    cls = "ld-source warn" if warn else "ld-source"
    return f'<div class="{cls}">{_e(text)}</div>'


def side_title(text: str) -> str:
    """Return a quiet monospace section label."""
    return f'<div class="ld-side-title">{_e(text)}</div>'


# ---------------------------------------------------------------------------
# Plotly
# ---------------------------------------------------------------------------
def plotly_layout(**overrides: Any) -> dict[str, Any]:
    """Return shared crisp white Plotly layout settings."""
    base: dict[str, Any] = {
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font": {"family": FONT_BODY, "color": INK, "size": 12},
        "title": {"text": None},
        "hoverlabel": {
            "bgcolor": "#FFFFFF",
            "bordercolor": CARD_BORDER,
            "font": {"family": FONT_BODY, "color": INK, "size": 12},
        },
        "xaxis": {
            "gridcolor": GRID,
            "zeroline": False,
            "linecolor": CARD_BORDER,
            "title": {"font": {"color": SLATE, "size": 12}},
            "tickfont": {"color": SLATE},
        },
        "yaxis": {
            "gridcolor": GRID,
            "zeroline": False,
            "linecolor": CARD_BORDER,
            "title": {"font": {"color": SLATE, "size": 12}},
            "tickfont": {"color": SLATE},
        },
    }
    base.update(overrides)
    return base


def style_figure(fig: go.Figure) -> go.Figure:
    """Apply the shared crisp white layout without modifying margins."""
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": FONT_BODY, "color": INK},
        hoverlabel={
            "bgcolor": "#FFFFFF",
            "bordercolor": CARD_BORDER,
            "font": {"family": FONT_BODY, "color": INK, "size": 12},
        },
    )
    fig.update_xaxes(gridcolor=GRID, linecolor=CARD_BORDER, tickfont={"color": SLATE})
    fig.update_yaxes(gridcolor=GRID, linecolor=CARD_BORDER, tickfont={"color": SLATE})
    return fig


# ---------------------------------------------------------------------------
# Streamlit helpers
# ---------------------------------------------------------------------------
def inject_css() -> None:
    """Inject fonts and the stylesheet once per run."""
    st.markdown(CSS, unsafe_allow_html=True)


def author_footer(note: str = "") -> str:
    """Footer with DeliveryIQ label and optional context note."""
    tail = f" · {note}" if note else ""
    return f'<div class="author-foot">DeliveryIQ{tail}</div>'


def render(html: str) -> None:
    """Render a builder's HTML string."""
    st.markdown(html, unsafe_allow_html=True)


@contextmanager
def card(
    title: str, takeaway: str | None = None, tip: str | None = None
) -> Iterator[None]:
    """Flat hairline-bordered panel with a clean heading and optional takeaway."""
    with st.container(border=True):
        render(card_heading(title, takeaway, tip))
        yield
