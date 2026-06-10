"""Dark theme for Streamlit dashboard."""

from __future__ import annotations

import html
from contextlib import contextmanager
from typing import Iterator

import streamlit as st

ACCENT_CYAN = "#22d3ee"
ACCENT_BLUE = "#6366f1"
ACCENT_PURPLE = "#a855f7"
ACCENT_GREEN = "#34d399"
BG_DEEP = "#070b14"
GLASS_BG = "rgba(12, 18, 32, 0.96)"
GLASS_BORDER = "rgba(99, 102, 241, 0.22)"
MAX_CONTENT_PX = 1600


def inject_dashboard_theme() -> None:
    """
    Inject global dashboard CSS on every script run.

    Streamlit reruns the full script on most widget interactions; CSS from
    st.markdown is not persisted across reruns. A session flag must NOT skip
    re-injection or the page falls back to the default (legacy-looking) theme.
    """
    st.session_state["_bc_theme_v8"] = True
    st.session_state["dashboard_theme"] = "v8"
    st.markdown(
        f"""
<style>
:root {{
  --bc-bg: {BG_DEEP};
  --bc-glass: {GLASS_BG};
  --bc-border: {GLASS_BORDER};
  --bc-cyan: {ACCENT_CYAN};
  --bc-blue: {ACCENT_BLUE};
  --bc-purple: {ACCENT_PURPLE};
  --bc-green: {ACCENT_GREEN};
  --bc-text: #e2e8f0;
  --bc-muted: #94a3b8;
  --bc-max: {MAX_CONTENT_PX}px;
  --bc-radius: 14px;
  --bc-gap: 20px;
}}

.stApp {{
  background: var(--bc-bg);
  background-image:
    radial-gradient(ellipse 70% 45% at 50% -10%, rgba(99, 102, 241, 0.12), transparent),
    linear-gradient(rgba(34, 211, 238, 0.025) 1px, transparent 1px),
    linear-gradient(90deg, rgba(34, 211, 238, 0.025) 1px, transparent 1px);
  background-size: 100% 100%, 40px 40px, 40px 40px;
  font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
  color: var(--bc-text);
}}

.block-container {{
  max-width: var(--bc-max) !important;
  padding-top: 1.25rem;
  padding-bottom: 2rem;
}}

header[data-testid="stHeader"] {{
  background: transparent;
}}

section[data-testid="stSidebar"] {{
  background: rgba(8, 12, 22, 0.98) !important;
  border-right: 1px solid var(--bc-border);
}}

section[data-testid="stSidebar"] .stMarkdown h3 {{
  color: var(--bc-cyan);
  font-size: 0.8rem;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  font-weight: 600;
}}

[data-testid="stVerticalBlockBorderWrapper"] {{
  margin-bottom: var(--bc-gap) !important;
}}

[data-testid="stVerticalBlockBorderWrapper"] > div {{
  background: var(--bc-glass) !important;
  border: 1px solid var(--bc-border) !important;
  border-radius: var(--bc-radius) !important;
  box-shadow: 0 2px 16px rgba(0, 0, 0, 0.2);
  padding: 0.5rem 0.85rem 0.85rem;
}}

[data-testid="stHtml"] {{
  margin-bottom: 0;
}}

.bc-hero-box {{
  margin-bottom: 1.25rem;
  padding: 1.1rem 1.35rem;
  border-radius: var(--bc-radius);
  background: linear-gradient(135deg, rgba(15, 23, 42, 0.96), rgba(22, 30, 52, 0.88));
  border: 1px solid rgba(99, 102, 241, 0.45);
  box-shadow:
    inset 0 1px 0 rgba(255, 255, 255, 0.06),
    0 0 20px rgba(99, 102, 241, 0.18),
    0 0 36px rgba(34, 211, 238, 0.1);
  position: relative;
  overflow: hidden;
}}

.bc-hero-box::before {{
  content: '';
  position: absolute;
  inset: 0;
  border-radius: inherit;
  padding: 1px;
  background: linear-gradient(
    120deg,
    rgba(34, 211, 238, 0.85),
    rgba(99, 102, 241, 0.7),
    rgba(168, 85, 247, 0.75),
    rgba(34, 211, 238, 0.85)
  );
  -webkit-mask: linear-gradient(#fff 0 0) content-box, linear-gradient(#fff 0 0);
  -webkit-mask-composite: xor;
  mask-composite: exclude;
  pointer-events: none;
}}

.bc-hero-title {{
  position: relative;
  z-index: 1;
  font-size: 1.35rem;
  font-weight: 700;
  letter-spacing: -0.02em;
  line-height: 1.35;
  margin: 0;
  padding: 0;
  color: #f1f5f9;
}}

/* Streamlit mirrors st.html text as a plain paragraph — hide duplicates */
[data-testid="stHtml"]:has(.bc-hero-box) + [data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"]:has(.bc-hero-box) p {{
  display: none !important;
  height: 0 !important;
  margin: 0 !important;
  padding: 0 !important;
  overflow: hidden !important;
}}

.bc-panel-title {{
  font-size: 0.72rem;
  font-weight: 600;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: var(--bc-muted);
  margin: 0 0 0.85rem 0;
}}

.bc-divider {{
  height: 1px;
  background: rgba(99, 102, 241, 0.15);
  margin: 0.75rem 0 1rem;
}}

.bc-workstation {{
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 0.85rem;
  margin-bottom: 1rem;
}}

@media (max-width: 1000px) {{
  .bc-workstation {{ grid-template-columns: 1fr; }}
}}

.bc-work-card {{
  padding: 1rem;
  border-radius: 12px;
  background: rgba(15, 23, 42, 0.65);
  border: 1px solid rgba(148, 163, 184, 0.1);
}}

.bc-work-card.miner {{ border-left: 3px solid #fbbf24; }}
.bc-work-card.ai {{ border-left: 3px solid var(--bc-cyan); }}
.bc-work-card.opt {{ border-left: 3px solid var(--bc-purple); }}

.bc-work-title {{
  font-size: 0.85rem;
  font-weight: 700;
  margin-bottom: 0.65rem;
  color: #f1f5f9;
  letter-spacing: 0.02em;
}}

.bc-work-stat-row {{
  display: flex;
  justify-content: space-between;
  font-size: 0.78rem;
  padding: 0.3rem 0;
  color: var(--bc-muted);
}}

.bc-work-stat-row span:last-child {{
  color: #e2e8f0;
  font-family: 'Cascadia Code', Consolas, monospace;
  font-weight: 500;
}}

div[data-testid="stMetric"] {{
  background: rgba(15, 23, 42, 0.5);
  border: 1px solid rgba(99, 102, 241, 0.12);
  border-radius: 10px;
  padding: 0.55rem 0.75rem;
}}

div[data-testid="stMetricLabel"] {{
  font-size: 0.68rem !important;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--bc-muted) !important;
}}

div[data-testid="stMetricValue"] {{
  font-size: 1.25rem !important;
  font-weight: 700 !important;
  color: #f8fafc !important;
}}

div[data-testid="stDataFrame"] {{
  border: 1px solid rgba(99, 102, 241, 0.15);
  border-radius: 10px;
  overflow: hidden;
  background: rgba(15, 23, 42, 0.85);
}}

div[data-testid="stDataFrame"] [data-testid="glideDataEditor"],
div[data-testid="stDataFrame"] [role="grid"],
div[data-testid="stDataFrame"] [role="gridcell"],
div[data-testid="stDataFrame"] [role="columnheader"],
div[data-testid="stDataFrame"] canvas {{
  color: #e2e8f0 !important;
  --gdg-bg-cell: rgba(15, 23, 42, 0.95);
  --gdg-bg-header: rgba(30, 41, 59, 0.98);
  --gdg-text-dark: #e2e8f0;
  --gdg-text-medium: #cbd5e1;
  --gdg-text-light: #94a3b8;
  --gdg-border-color: rgba(99, 102, 241, 0.2);
}}

[data-testid="stTable"] table {{
  color: #e2e8f0 !important;
  background: rgba(15, 23, 42, 0.9);
}}

[data-testid="stTable"] thead th {{
  color: #94a3b8 !important;
  background: rgba(30, 41, 59, 0.95) !important;
}}

[data-testid="stTable"] tbody td {{
  color: #e2e8f0 !important;
  background: rgba(15, 23, 42, 0.85) !important;
}}

.stButton > button {{
  border-radius: 8px;
  font-weight: 600;
  font-size: 0.85rem;
  border: 1px solid rgba(99, 102, 241, 0.3);
  background: rgba(99, 102, 241, 0.12);
}}

.stButton > button[kind="primary"] {{
  background: linear-gradient(135deg, rgba(99,102,241,0.5), rgba(34,211,238,0.3));
  border-color: rgba(34, 211, 238, 0.4);
  color: #fff;
}}

.stTabs [data-baseweb="tab-list"] {{
  gap: 0.35rem;
  background: transparent;
}}

.stTabs [data-baseweb="tab"] {{
  border-radius: 8px;
  padding: 0.4rem 0.85rem;
  font-size: 0.82rem;
  font-weight: 600;
}}

.stTabs [aria-selected="true"] {{
  background: rgba(99, 102, 241, 0.2) !important;
  color: var(--bc-cyan) !important;
}}

/* Keep page bright during reruns / fragment refresh (no grey dim overlay) */
.stApp[data-test-script-state="running"] .main,
.stApp[data-test-script-state="running"] section.main,
.stApp[data-test-script-state="running"] [data-testid="stAppViewContainer"] {{
  opacity: 1 !important;
  filter: none !important;
}}

.stApp[data-test-script-state="running"]::before,
.stApp[data-test-script-state="running"]::after {{
  display: none !important;
}}

/* Glass-styled alerts — match hero instead of flat green/grey boxes */
div[data-testid="stAlert"] {{
  background: linear-gradient(135deg, rgba(15, 23, 42, 0.96), rgba(22, 30, 52, 0.9)) !important;
  border: 1px solid rgba(99, 102, 241, 0.35) !important;
  border-radius: var(--bc-radius) !important;
  color: var(--bc-text) !important;
  box-shadow: 0 0 16px rgba(99, 102, 241, 0.12);
}}

div[data-testid="stAlert"] p,
div[data-testid="stAlert"] [data-testid="stMarkdownContainer"] {{
  color: #e2e8f0 !important;
}}

div[data-testid="stNotification"] {{
  background: rgba(15, 23, 42, 0.98) !important;
  border: 1px solid rgba(34, 211, 238, 0.35) !important;
}}

.bc-status-chip {{
  margin: 0 0 0.85rem 0;
  padding: 0.65rem 1rem;
  border-radius: 10px;
  font-size: 0.88rem;
  line-height: 1.45;
  border: 1px solid rgba(99, 102, 241, 0.35);
  background: linear-gradient(135deg, rgba(15, 23, 42, 0.96), rgba(22, 30, 52, 0.88));
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.05), 0 0 14px rgba(99, 102, 241, 0.1);
  color: #e2e8f0;
}}

.bc-status-chip.success {{
  border-color: rgba(52, 211, 153, 0.45);
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.05), 0 0 18px rgba(52, 211, 153, 0.12);
}}

.bc-status-chip.info {{
  border-color: rgba(34, 211, 238, 0.35);
}}

.bc-status-chip.error {{
  border-color: rgba(248, 113, 113, 0.45);
}}

.bc-status-chip strong,
.bc-status-chip .bc-accent {{
  color: var(--bc-cyan);
  font-weight: 600;
}}

/* Plotly charts sit on white canvas — override inherited light theme text */
[data-testid="stPlotlyChart"] .js-plotly-plot .plotly .gtitle,
[data-testid="stPlotlyChart"] .js-plotly-plot .plotly .xtitle,
[data-testid="stPlotlyChart"] .js-plotly-plot .plotly .ytitle,
[data-testid="stPlotlyChart"] .js-plotly-plot .plotly .xtick text,
[data-testid="stPlotlyChart"] .js-plotly-plot .plotly .ytick text,
[data-testid="stPlotlyChart"] .js-plotly-plot .plotly .legendtext,
[data-testid="stPlotlyChart"] .js-plotly-plot .plotly text.slicetext,
[data-testid="stPlotlyChart"] .js-plotly-plot .plotly .annotation-text,
[data-testid="stPlotlyChart"] .js-plotly-plot .plotly .barlayer text,
[data-testid="stPlotlyChart"] .js-plotly-plot .plotly .polarlayer text {{
  fill: #0f172a !important;
  color: #0f172a !important;
  font-weight: 600 !important;
}}
</style>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(title: str, icon: str = "") -> None:
    label = html.escape(title)
    st.markdown(f'<div class="bc-panel-title">{label}</div>', unsafe_allow_html=True)


@contextmanager
def section_card(title: str, icon: str = "") -> Iterator[None]:
    with st.container(border=True):
        render_section_header(title, icon)
        yield


def render_workstation_cards(cards: list[dict]) -> None:
    parts = ['<div class="bc-workstation">']
    for c in cards:
        variant = html.escape(c.get("variant", "miner"))
        parts.append(f'<div class="bc-work-card {variant}">')
        parts.append(f'<div class="bc-work-title">{html.escape(c["title"])}</div>')
        for label, val in c.get("stats", []):
            parts.append(
                f'<div class="bc-work-stat-row"><span>{html.escape(label)}</span>'
                f"<span>{html.escape(str(val))}</span></div>"
            )
        parts.append("</div>")
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def render_status_chip(message: str, variant: str = "info") -> None:
    """Themed inline status (replaces st.success / st.info for consistent shiny UI)."""
    safe = html.escape(message)
    # Allow **bold** from markdown-style input
    safe = safe.replace("**", "").replace("`", "")
    cls = variant if variant in ("success", "info", "warn", "error") else "info"
    markup = f'<div class="bc-status-chip {cls}">{safe}</div>'
    st.markdown(markup, unsafe_allow_html=True)


def render_hero(title: str) -> None:
    """Single title in a shiny bordered box."""
    safe = html.escape(title)
    markup = f'<div class="bc-hero-box"><div class="bc-hero-title">{safe}</div></div>'
    if hasattr(st, "html"):
        st.html(markup)
    else:
        st.markdown(markup, unsafe_allow_html=True)
