"""
Visual layer for the Phase 2d dashboard.

Presentation only: nothing in here scores, loads or changes data. Every
function either injects CSS, returns an HTML string for
st.markdown(..., unsafe_allow_html=True), or returns a Plotly figure.

Severity tiers/colors mirror risk_scoring.SEVERITY_TIERS
(Low <25, Medium 25-49, High 50-74, Critical >=75).
"""
import html

import plotly.graph_objects as go
import streamlit as st

SEV_COLORS = {"Low": "#22c55e", "Medium": "#f59e0b", "High": "#ff8a3d", "Critical": "#ff3b5c"}
SEV_ORDER = ["Low", "Medium", "High", "Critical"]
TIER_BANDS = [(0, 25, "Low"), (25, 50, "Medium"), (50, 75, "High"), (75, 100, "Critical")]

def _stretch_kwargs() -> dict:
    """Streamlit >= 1.50 wants width="stretch"; older versions only know
    use_container_width=True. Pick whichever this install understands."""
    try:
        major, minor = (int(x) for x in st.__version__.split(".")[:2])
    except ValueError:
        return {"use_container_width": True}
    return {"width": "stretch"} if (major, minor) >= (1, 50) else {"use_container_width": True}


STRETCH = _stretch_kwargs()

import inspect as _inspect

_PLOTLY_HAS_KEY = "key" in _inspect.signature(st.plotly_chart).parameters


def chart_kw(key: str) -> dict:
    """kwargs for st.plotly_chart: stretch to container + a unique key where supported."""
    kw = dict(STRETCH)
    if _PLOTLY_HAS_KEY:
        kw["key"] = key
    return kw

ACCENT = "#22d3ee"
ACCENT2 = "#8b5cf6"
TEXT = "#e6edf7"
MUTED = "#8da2c0"
GRID = "rgba(141,162,192,0.15)"

PIPELINE_STAGES = [("Attacker", "🖥️"), ("Network / Logs", "📡"), ("Detection Model", "🧠"), ("Risk Score", "⚠️")]


def _hex_rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def severity_for(score: float) -> str:
    for low, _, name in reversed(TIER_BANDS):
        if score >= low:
            return name
    return "Low"


# --------------------------------------------------------------------------
# Global CSS
# --------------------------------------------------------------------------

_CSS = """
<style>
.block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1250px; }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #0d1628 0%, #0b1220 100%); border-right: 1px solid #1f2b45; }
[data-testid="stSidebar"] .stRadio label { padding: 4px 0; }
h1, h2, h3, h4 { letter-spacing: .2px; }

/* buttons */
.stButton > button[kind="primary"] {
  background: linear-gradient(90deg, #0891b2, #7c3aed); border: 0; color: #fff; font-weight: 700;
  padding: .55rem 1.2rem; border-radius: 10px; box-shadow: 0 4px 18px rgba(124,58,237,.35);
}
.stButton > button[kind="primary"]:hover { filter: brightness(1.12); transform: translateY(-1px); }
.stButton > button:not([kind="primary"]) { border-radius: 10px; border: 1px solid #2a3a5c; }

/* native metrics -> cards */
[data-testid="stMetric"] {
  background: #111a2e; border: 1px solid #1f2b45; border-radius: 14px; padding: 14px 16px;
}

/* hero */
.hero {
  position: relative; overflow: hidden; border-radius: 18px; padding: 26px 30px; margin-bottom: 18px;
  background: radial-gradient(1200px 300px at 85% -40%, rgba(139,92,246,.45), transparent 60%),
              radial-gradient(900px 280px at 0% 120%, rgba(34,211,238,.30), transparent 60%),
              linear-gradient(135deg, #0f1b33, #0b1220);
  border: 1px solid #22345a;
}
.hero:before {
  content: ""; position: absolute; inset: 0; opacity: .25;
  background-image: linear-gradient(rgba(141,162,192,.18) 1px, transparent 1px),
                    linear-gradient(90deg, rgba(141,162,192,.18) 1px, transparent 1px);
  background-size: 34px 34px;
  -webkit-mask-image: linear-gradient(90deg, transparent, #000 70%); mask-image: linear-gradient(90deg, transparent, #000 70%);
}
.hero h1 { position: relative; margin: 0; font-size: 2rem; color: #fff; }
.hero p { position: relative; margin: 6px 0 0; color: #b5c4dc; font-size: 1.0rem; max-width: 780px; }
.hero .chip {
  position: relative; display: inline-flex; align-items: center; gap: 7px; margin-top: 12px;
  padding: 4px 12px; border-radius: 999px; font-size: .78rem; font-weight: 600; letter-spacing: .4px;
  background: rgba(34,211,238,.12); color: #67e8f9; border: 1px solid rgba(34,211,238,.35);
}
.hero .chip .dot { width: 8px; height: 8px; border-radius: 50%; background: #22d3ee; animation: blink 1.6s infinite; }
@keyframes blink { 0%,100% { opacity: 1; } 50% { opacity: .25; } }

/* KPI cards */
.kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 14px; margin: 6px 0 18px; }
.kpi { background: #111a2e; border: 1px solid #1f2b45; border-radius: 14px; padding: 16px 18px; position: relative; overflow: hidden; }
.kpi:before { content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 4px; background: var(--acc, #22d3ee); }
.kpi .label { color: #8da2c0; font-size: .74rem; text-transform: uppercase; letter-spacing: 1.1px; font-weight: 600; }
.kpi .value { color: #fff; font-size: 2.0rem; font-weight: 800; line-height: 1.15; margin-top: 4px; }
.kpi .sub { color: var(--acc, #22d3ee); font-size: .8rem; margin-top: 2px; font-weight: 600; }

/* severity pill */
.sev { display: inline-block; padding: 2px 11px; border-radius: 999px; font-size: .78rem; font-weight: 800; letter-spacing: .5px; color: #fff; }
.sev-note { color: #8da2c0; font-size: .8rem; margin-left: 6px; }

/* attack path */
.pipe { display: flex; align-items: center; gap: 0; margin: 4px 0 16px; }
.pipe .node {
  flex: 1; text-align: center; padding: 14px 8px; border-radius: 14px; background: #111a2e; border: 1px solid #1f2b45;
  color: #8da2c0; font-weight: 600; transition: all .25s; font-size: .92rem;
}
.pipe .node .ic { font-size: 1.5rem; display: block; margin-bottom: 2px; }
.pipe .node.done { border-color: rgba(34,211,238,.5); color: #67e8f9; background: rgba(34,211,238,.07); }
.pipe .node.active {
  color: #fff; border-color: #ff3b5c; background: linear-gradient(135deg, #7f1d2d, #3b0f1a);
  box-shadow: 0 0 0 0 rgba(255,59,92,.6), 0 0 26px rgba(255,59,92,.45); animation: ring 1.3s infinite; transform: scale(1.05);
}
.pipe .arrow { width: 34px; text-align: center; color: #3b4d73; font-size: 1.2rem; }
.pipe .arrow.lit { color: #22d3ee; }
@keyframes ring { 0% { box-shadow: 0 0 0 0 rgba(255,59,92,.55), 0 0 26px rgba(255,59,92,.45); } 70% { box-shadow: 0 0 0 14px rgba(255,59,92,0), 0 0 26px rgba(255,59,92,.45); } 100% { box-shadow: 0 0 0 0 rgba(255,59,92,0), 0 0 26px rgba(255,59,92,.45); } }

/* priority alert panel */
.alert { border-radius: 16px; padding: 18px 22px; border: 1px solid var(--c); background: linear-gradient(135deg, var(--bg1), var(--bg2)); color: #fff; }
.alert .top { display: flex; align-items: center; gap: 12px; flex-wrap: wrap; }
.alert .title { font-size: 1.2rem; font-weight: 800; }
.alert .meta { color: #cbd5e1; font-size: .9rem; margin-top: 4px; }
.alert .action { margin-top: 10px; padding-top: 10px; border-top: 1px solid rgba(255,255,255,.14); font-size: .92rem; }
.alert.pulse { animation: alertpulse 1.5s infinite; }
@keyframes alertpulse { 0% { box-shadow: 0 0 0 0 rgba(255,59,92,.55); } 70% { box-shadow: 0 0 0 16px rgba(255,59,92,0); } 100% { box-shadow: 0 0 0 0 rgba(255,59,92,0); } }

/* event detail card */
.detail { background: #111a2e; border: 1px solid #1f2b45; border-radius: 14px; padding: 14px 18px; }
.detail .row { display: flex; justify-content: space-between; gap: 12px; padding: 5px 0; border-bottom: 1px dashed #22304e; font-size: .9rem; }
.detail .row:last-child { border-bottom: 0; }
.detail .k { color: #8da2c0; } .detail .v { color: #fff; font-weight: 600; text-align: right; }

/* event feed */
.feed { display: flex; flex-direction: column; gap: 8px; }
.feed .item { display: flex; align-items: center; gap: 14px; background: #111a2e; border: 1px solid #1f2b45; border-left: 5px solid var(--c); border-radius: 12px; padding: 10px 14px; }
.feed .score { min-width: 56px; text-align: center; font-weight: 800; font-size: 1.15rem; color: var(--c); }
.feed .main { flex: 1; min-width: 0; }
.feed .name { font-weight: 700; color: #fff; }
.feed .sub { color: #8da2c0; font-size: .8rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.empty { color: #8da2c0; padding: 18px; text-align: center; border: 1px dashed #2a3a5c; border-radius: 12px; }
</style>
"""


def inject_global_css() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------
# HTML components (all return strings — no leading indentation, so Markdown
# never mistakes them for code blocks)
# --------------------------------------------------------------------------

def sidebar_brand() -> None:
    st.sidebar.markdown(
        "<div style='padding:6px 0 10px'>"
        "<div style='font-size:1.5rem;font-weight:800;color:#fff'>🛡️ Hybrid IDS</div>"
        "<div style='color:#8da2c0;font-size:.82rem;margin-top:2px'>AI intrusion detection &amp; risk analytics</div>"
        "</div>",
        unsafe_allow_html=True,
    )


def hero(title: str, subtitle: str = "", chip: str = "") -> None:
    chip_html = f"<div class='chip'><span class='dot'></span>{html.escape(chip)}</div>" if chip else ""
    st.markdown(
        f"<div class='hero'><h1>{html.escape(title)}</h1>"
        f"<p>{subtitle}</p>{chip_html}</div>",
        unsafe_allow_html=True,
    )


def kpi_cards_html(items) -> str:
    """items: iterable of (label, value, sub, accent_hex)."""
    cards = "".join(
        f"<div class='kpi' style='--acc:{acc}'><div class='label'>{html.escape(str(label))}</div>"
        f"<div class='value'>{html.escape(str(value))}</div><div class='sub'>{html.escape(str(sub))}</div></div>"
        for label, value, sub, acc in items
    )
    return f"<div class='kpi-grid'>{cards}</div>"


def severity_pill(severity: str, borderline: bool = False) -> str:
    color = SEV_COLORS.get(severity, "#64748b")
    pill = f"<span class='sev' style='background:{color}'>{html.escape(str(severity))}</span>"
    if borderline:
        pill += "<span class='sev-note'>borderline — review recommended</span>"
    return pill


def pipeline_html(stage: str = "") -> str:
    names = [n for n, _ in PIPELINE_STAGES]
    idx = names.index(stage) if stage in names else -1
    parts = []
    for i, (name, icon) in enumerate(PIPELINE_STAGES):
        cls = "node active" if i == idx else ("node done" if 0 <= idx and i < idx else "node")
        parts.append(f"<div class='{cls}'><span class='ic'>{icon}</span>{html.escape(name)}</div>")
        if i < len(PIPELINE_STAGES) - 1:
            lit = " lit" if 0 <= idx and i < idx else ""
            parts.append(f"<div class='arrow{lit}'>&#10132;</div>")
    return f"<div class='pipe'>{''.join(parts)}</div>"


def event_detail_html(rows, severity: str, borderline: bool = False) -> str:
    body = "".join(
        f"<div class='row'><span class='k'>{html.escape(str(k))}</span><span class='v'>{html.escape(str(v))}</span></div>"
        for k, v in rows
    )
    body += f"<div class='row'><span class='k'>Severity</span><span class='v'>{severity_pill(severity, borderline)}</span></div>"
    return f"<div class='detail'>{body}</div>"


def alert_panel_html(top: dict, action: str) -> str:
    sev = top.get("severity", "Low")
    color = SEV_COLORS.get(sev, "#22c55e")
    urgent = sev in ("Critical", "High")
    bg1, bg2 = (_hex_rgba(color, 0.38), _hex_rgba(color, 0.12)) if urgent else (_hex_rgba(color, 0.22), _hex_rgba(color, 0.08))
    name = html.escape(str(top.get("detected") or ("Normal activity" if sev == "Low" else "Unclassified")))
    source = html.escape(str(top.get("source", "")))
    return (
        f"<div class='alert{' pulse' if urgent else ''}' style='--c:{color};--bg1:{bg1};--bg2:{bg2}'>"
        f"<div class='top'><span class='title'>{name}</span>{severity_pill(sev)}"
        f"<span class='title' style='margin-left:auto'>{top.get('risk_score', 0)}<span style='font-size:.8rem;color:#cbd5e1'> / 100</span></span></div>"
        f"<div class='meta'>from {source}</div>"
        f"<div class='action'><b>Recommended action:</b> {html.escape(str(action))}</div></div>"
    )


def feed_html(log, limit: int = 8) -> str:
    if not log:
        return "<div class='empty'>No events yet — send one from the console or the attack injector.</div>"
    items = []
    for e in log[:limit]:
        sev = e.get("severity", "Low")
        color = SEV_COLORS.get(sev, "#64748b")
        title = html.escape(str(e.get("detected") or ("Normal activity" if sev == "Low" else "Unclassified")))
        truth = html.escape(str(e.get("true_label", "")))
        src = html.escape(str(e.get("source", "")))
        when = html.escape(str(e.get("received_at", "")))
        items.append(
            f"<div class='item' style='--c:{color}'><div class='score'>{e.get('risk_score', 0)}</div>"
            f"<div class='main'><div class='name'>{title}</div>"
            f"<div class='sub'>true label: {truth} &middot; {src} &middot; {when}</div></div>"
            f"{severity_pill(sev, e.get('borderline', False))}</div>"
        )
    return f"<div class='feed'>{''.join(items)}</div>"


# --------------------------------------------------------------------------
# Plotly figures
# --------------------------------------------------------------------------

def _base_layout(fig, height: int, title: str = "") -> None:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=36 if title else 10, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXT), title=dict(text=title, font=dict(size=14, color=MUTED), x=0.01),
        showlegend=False,
    )


def heartbeat_figure(history, height: int = 290, window: int = 0) -> go.Figure:
    """window > 0 shows only the most recent N points (x keeps true event numbers)."""
    fig = go.Figure()
    for low, high, name in TIER_BANDS:
        fig.add_hrect(y0=low, y1=high, fillcolor=_hex_rgba(SEV_COLORS[name], 0.07), line_width=0, layer="below")
        fig.add_annotation(xref="paper", x=1.0, y=(low + high) / 2, text=name, showarrow=False, xanchor="right",
                           font=dict(size=10, color=_hex_rgba(SEV_COLORS[name], 0.9)))
    history = list(history)
    offset = 0
    if window and len(history) > window:
        offset = len(history) - window
        history = history[-window:]
    if history:
        xs = list(range(offset + 1, offset + len(history) + 1))
        colors = [SEV_COLORS[severity_for(v)] for v in history]
        fig.add_trace(go.Scatter(x=xs, y=history, mode="lines", line=dict(color=ACCENT, width=2.5, shape="spline", smoothing=0.5),
                                 fill="tozeroy", fillcolor=_hex_rgba(ACCENT, 0.12), hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=xs, y=history, mode="markers",
                                 marker=dict(size=[16 if i == len(xs) - 1 else 9 for i in range(len(xs))], color=colors,
                                             line=dict(color="#0b1220", width=2)),
                                 hovertemplate="event %{x}<br>risk %{y}<extra></extra>"))
    else:
        fig.add_annotation(text="Waiting for events…", xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False,
                           font=dict(size=16, color=MUTED))
    fig.update_yaxes(range=[0, 100], gridcolor=GRID, zeroline=False, title_text="risk score")
    fig.update_xaxes(gridcolor=GRID, zeroline=False, title_text="event #", dtick=1 if len(history) < 15 else None)
    _base_layout(fig, height)
    return fig


def gauge_figure(score: float, height: int = 230) -> go.Figure:
    sev = severity_for(score)
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=score, number=dict(font=dict(size=44, color="#fff")),
        gauge=dict(
            axis=dict(range=[0, 100], tickcolor=MUTED, tickfont=dict(color=MUTED)),
            bar=dict(color=SEV_COLORS[sev], thickness=0.32), bgcolor="rgba(0,0,0,0)", borderwidth=0,
            steps=[dict(range=[lo, hi], color=_hex_rgba(SEV_COLORS[n], 0.22)) for lo, hi, n in TIER_BANDS],
        ),
        title=dict(text=f"Latest risk · {sev}", font=dict(size=14, color=MUTED)),
    ))
    _base_layout(fig, height)
    fig.update_layout(margin=dict(l=20, r=20, t=50, b=0))
    return fig


def severity_bar_figure(counts, height: int = 280, title: str = "") -> go.Figure:
    values = [int(counts.get(s, 0)) for s in SEV_ORDER]
    fig = go.Figure(go.Bar(x=SEV_ORDER, y=values, marker_color=[SEV_COLORS[s] for s in SEV_ORDER],
                           text=values, textposition="outside", cliponaxis=False,
                           hovertemplate="%{x}: %{y}<extra></extra>"))
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    fig.update_xaxes(showgrid=False)
    _base_layout(fig, height, title)
    return fig


def weights_bar_figure(series, height: int = 320, title: str = "") -> go.Figure:
    s = series.sort_values()
    fig = go.Figure(go.Bar(
        x=s.values, y=list(s.index), orientation="h", text=[f"{v:.2f}" for v in s.values], textposition="outside",
        cliponaxis=False, marker=dict(color=s.values, colorscale=[[0, "#0e7490"], [0.5, ACCENT], [1, ACCENT2]], line=dict(width=0)),
        hovertemplate="%{y}: %{x:.2f}<extra></extra>",
    ))
    fig.update_xaxes(gridcolor=GRID, zeroline=False, range=[0, max(1.0, float(s.max()) * 1.15)])
    fig.update_yaxes(showgrid=False)
    _base_layout(fig, height, title)
    return fig
