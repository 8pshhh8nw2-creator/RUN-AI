import base64
import datetime as _dt
import math
import random

import plotly.io as pio
import streamlit as st

pio.templates.default = "plotly_dark"
PLOTLY_FONT = dict(family="Inter, sans-serif", color="#B8C2D0")


def style_fig(fig, height=None):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=PLOTLY_FONT, title_font=dict(family="Space Grotesk, sans-serif", color="#E8ECF2", size=16),
        margin=dict(t=50, l=10, r=10, b=10),
    )
    if height:
        fig.update_layout(height=height)
    return fig


def get_svg_url(svg_string):
    b64 = base64.b64encode(svg_string.encode('utf-8')).decode('utf-8')
    return f"data:image/svg+xml;base64,{b64}"


def header_block(kicker, title, subtitle, image_url=None, image_tag=None):
    st.markdown("<div class='telemetry-bar'></div>", unsafe_allow_html=True)
    if image_url:
        col_txt, col_img = st.columns([1.4, 1])
        with col_txt:
            st.markdown(f"""
            <div class="app-header">
                <div class="app-kicker"><span class="dot"></span>{kicker}</div>
                <h1 class="hero-title">{title}</h1>
                <p class="hero-sub">{subtitle}</p>
            </div>
            """, unsafe_allow_html=True)
        with col_img:
            st.markdown(f"""
            <div class="hero-media">
                <img src="{image_url}" />
                <div class="tag">{image_tag or ''}</div>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="app-header">
            <div class="app-kicker"><span class="dot"></span>{kicker}</div>
            <h1 class="hero-title">{title}</h1>
            <p class="hero-sub">{subtitle}</p>
        </div>
        """, unsafe_allow_html=True)


# =========================================================
# RUNAI · ILLUSTRAZIONI SPORT-TECH
# ---------------------------------------------------------
# Linguaggio visivo da "tavola tecnica / telemetria":
#   - linee sottili, griglia a punti, crocini agli angoli
#   - un solo colore d'accento (cambia THEME per cambiarlo)
#   - didascalia FIG.xx in alto, "SCHEMATIC" in basso:
#     le scene sono illustrazioni, NON risultati.
#   - nessun valore inventato: compaiono solo elementi veri
#     della tesi (52 sedute + 13 di test esterno, variabili
#     pre-seduta, split temporale, KPI SMA/ISLR/IITR/IDET).
# Animazioni SMIL leggere: se il renderer non le supporta,
# ogni scena resta completa e statica.
# =========================================================

THEME = "ice"             # "volt" | "ice" | "signal"
_THEMES = {
    "volt":   ("#C8FF2E", "#3EC9FF"),   # verde lime elettrico + azzurro
    "ice":    ("#00E5FF", "#5B8CFF"),   # coerente con la palette blu attuale
    "signal": ("#FF5A1F", "#FFC53D"),   # arancio segnale
}
ACC, ACC2 = _THEMES[THEME]
INK, MUTED, DIM, LINE, PANEL = "#E9EEF4", "#8C97A6", "#5A6573", "#27303B", "#0D1218"
SANS = "Inter, 'Helvetica Neue', Arial, sans-serif"
MONO = "'JetBrains Mono', 'IBM Plex Mono', Consolas, Menlo, monospace"
W, H = 1200, 500
_DASH = 'stroke-dasharray="2 5"'

N_TRAIN, N_TEST_EXT = 52, 13          # sedute reali del dataset
N_TEST_SPLIT = 12                     # ultime 12 sedute = test (split temporale)
FEATURES = ["km_7gg", "km", "dislivello", "temp", "vento",
            "umidita", "sonno", "stress", "lavoro_prima", "lavoro_ieri"]


# ---------------------------------------------------------
# Primitive
# ---------------------------------------------------------
def _t(x, y, s, size=13, fill=INK, weight=500, anchor="start", mono=True, op=1.0, ls=0.0):
    fam = MONO if mono else SANS
    lsp = f' letter-spacing="{ls}"' if ls else ""
    return (f'<text x="{x}" y="{y}" font-family="{fam}" font-size="{size}" font-weight="{weight}" '
            f'fill="{fill}" fill-opacity="{op}" text-anchor="{anchor}"{lsp}>{s}</text>')


def _anim(attr, v0, v1, dur, delay=0.0):
    """Valore iniziale tenuto per `delay`, poi easing fino a v1 (statico = finale)."""
    tot = dur + delay
    d = delay / tot if tot else 0
    return (f'<animate attributeName="{attr}" values="{v0};{v0};{v1}" keyTimes="0;{d:.4f};1" '
            f'dur="{tot:.2f}s" calcMode="spline" keySplines="0 0 1 1;0.3 0.7 0.2 1" fill="freeze"/>')


def _fade_in(delay, dur=0.5):
    return _anim("opacity", 0, 1, dur, delay)


def _draw(d, stroke, width=1.6, dur=1.6, delay=0.0, op=1.0, extra=""):
    """Tracciato che si disegna da solo."""
    return (f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="{width}" stroke-opacity="{op}" '
            f'stroke-linecap="round" stroke-linejoin="round" pathLength="1" stroke-dasharray="1 1" '
            f'stroke-dashoffset="0"{extra}>{_anim("stroke-dashoffset", 1, 0, dur, delay)}</path>')


def _smooth(pts, move="M"):
    """Curva Catmull-Rom -> Bezier che passa per i punti."""
    d = f"{move}{pts[0][0]:.1f},{pts[0][1]:.1f}"
    for i in range(len(pts) - 1):
        p0 = pts[i - 1] if i > 0 else pts[i]
        p1, p2 = pts[i], pts[i + 1]
        p3 = pts[i + 2] if i + 2 < len(pts) else p2
        c1 = (p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6)
        c2 = (p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6)
        d += f" C{c1[0]:.1f},{c1[1]:.1f} {c2[0]:.1f},{c2[1]:.1f} {p2[0]:.1f},{p2[1]:.1f}"
    return d


def _poly(pts):
    return "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts)


def _series(seed, n, start, drift, noise, smooth=3):
    r = random.Random(seed)
    v, raw = start, []
    for _ in range(n):
        v += drift + r.uniform(-noise, noise)
        raw.append(v)
    out = []
    for i in range(n):
        win = raw[max(0, i - smooth):i + smooth + 1]
        out.append(sum(win) / len(win))
    return out


def _defs():
    return (
        f'<pattern id="dots" width="22" height="22" patternUnits="userSpaceOnUse">'
        f'<circle cx="1" cy="1" r="1" fill="{MUTED}" fill-opacity="0.28"/></pattern>'
        f'<radialGradient id="fade" cx="50%" cy="50%" r="62%">'
        f'<stop offset="0%" stop-color="#fff" stop-opacity="1"/>'
        f'<stop offset="100%" stop-color="#fff" stop-opacity="0"/></radialGradient>'
        f'<mask id="vmask"><rect width="{W}" height="{H}" fill="url(#fade)"/></mask>'
        f'<linearGradient id="areaA" x1="0" y1="0" x2="0" y2="1">'
        f'<stop offset="0%" stop-color="{ACC}" stop-opacity="0.20"/>'
        f'<stop offset="100%" stop-color="{ACC}" stop-opacity="0"/></linearGradient>'
        f'<linearGradient id="areaB" x1="0" y1="0" x2="0" y2="1">'
        f'<stop offset="0%" stop-color="{ACC2}" stop-opacity="0.20"/>'
        f'<stop offset="100%" stop-color="{ACC2}" stop-opacity="0"/></linearGradient>'
        f'<linearGradient id="trail" x1="1" y1="0" x2="0" y2="0">'
        f'<stop offset="0%" stop-color="{ACC}" stop-opacity="0.14"/>'
        f'<stop offset="100%" stop-color="{ACC}" stop-opacity="0"/></linearGradient>'
        f'<linearGradient id="sweep" x1="0" y1="0" x2="1" y2="0">'
        f'<stop offset="0%" stop-color="{ACC}" stop-opacity="0"/>'
        f'<stop offset="50%" stop-color="{ACC}" stop-opacity="0.7"/>'
        f'<stop offset="100%" stop-color="{ACC}" stop-opacity="0"/></linearGradient>'
        f'<filter id="glow" x="-80%" y="-80%" width="260%" height="260%">'
        f'<feGaussianBlur stdDeviation="2.4" result="b"/>'
        f'<feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>'
    )


def _frame(fig, title, sub):
    m, L = 14, 18
    corners = "".join(
        f'<path d="M{x},{y + dy * L} L{x},{y} L{x + dx * L},{y}"/>'
        for x, y, dx, dy in ((m, m, 1, 1), (W - m, m, -1, 1), (m, H - m, 1, -1), (W - m, H - m, -1, -1)))
    ruler = "".join(
        f'<line x1="{40 + i * 8}" y1="{H - 24}" x2="{40 + i * 8}" y2="{H - 24 - (8 if i % 5 == 0 else 4)}"/>'
        for i in range(26))
    return (
        f'<g stroke="{MUTED}" stroke-width="1.5" fill="none" stroke-opacity="0.7">{corners}</g>'
        f'<rect x="40" y="34" width="8" height="8" fill="{ACC}"/>'
        + _t(56, 42, "RUNAI", 11, ACC, 700, ls=3)
        + _t(116, 42, f"/ FIG.{fig:02d}", 11, MUTED, 500, ls=2)
        + _t(40, 72, title, 22, INK, 600, mono=False, ls=0.3)
        + _t(40, 92, sub, 10.5, MUTED, 500, ls=1.4)
        + f'<g stroke="{DIM}" stroke-width="1">{ruler}</g>'
        + _t(256, H - 24, f"N-OF-1 · {N_TRAIN} + {N_TEST_EXT} SEDUTE", 10, DIM, 600, ls=2)
        + _t(W - 40, H - 24, "SCHEMATIC · NON IN SCALA", 10, DIM, 600, "end", ls=2)
    )


def _svg(body, fig, title, sub):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}">'
            f'<defs>{_defs()}</defs>'
            f'<rect width="{W}" height="{H}" fill="url(#dots)" mask="url(#vmask)"/>'
            f'{body}{_frame(fig, title, sub)}</svg>')


def _channel(x0, y0, w, h, idx, label, unit, vals, color=INK, delay=0.0, area=None, smooth=True):
    """Canale di telemetria: traccia su fascia con linee guida."""
    lo, hi = min(vals), max(vals)
    rng = (hi - lo) or 1.0
    pad = h * 0.14
    pts = [(x0 + w * i / (len(vals) - 1), y0 + pad + (h - 2 * pad) * (1 - (v - lo) / rng))
           for i, v in enumerate(vals)]
    d = _smooth(pts) if smooth else _poly(pts)
    out = [
        f'<line x1="{x0}" y1="{y0}" x2="{x0 + w}" y2="{y0}" stroke="{LINE}"/>',
        f'<line x1="{x0}" y1="{y0 + h}" x2="{x0 + w}" y2="{y0 + h}" stroke="{LINE}"/>',
        f'<line x1="{x0}" y1="{y0 + h / 2}" x2="{x0 + w}" y2="{y0 + h / 2}" stroke="{LINE}" stroke-dasharray="2 6"/>',
        _t(x0 + 10, y0 - 9, f"CH{idx}", 10, color, 700, ls=1.5),
        _t(x0 + 46, y0 - 9, label, 10, MUTED, 600, ls=1.5),
        _t(x0 + w, y0 - 9, unit, 10, DIM, 500, "end", ls=1),
    ]
    if area:
        out.append(f'<path d="{d} L{x0 + w},{y0 + h} L{x0},{y0 + h} Z" fill="url(#{area})">{_fade_in(delay + 0.8, 1.0)}</path>')
    out.append(_draw(d, color, 1.6, 1.8, delay))
    return "".join(out)


def _cursor(x0, x1, y0, y1, dur=8.0, begin=2.0):
    return (f'<g><rect x="{x0 - 46}" y="{y0}" width="46" height="{y1 - y0}" fill="url(#trail)"/>'
            f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y1}" stroke="{ACC}" stroke-width="1.2"/>'
            f'<rect x="{x0 - 3.5}" y="{y0 - 7}" width="7" height="7" fill="{ACC}"/>'
            f'<animateTransform attributeName="transform" type="translate" values="0 0;{x1 - x0} 0" '
            f'dur="{dur}s" begin="{begin}s" repeatCount="indefinite"/></g>')


def _x_axis(x0, w, y, labels, unit=""):
    out = [f'<line x1="{x0}" y1="{y}" x2="{x0 + w}" y2="{y}" stroke="{MUTED}" stroke-opacity="0.5"/>']
    n = len(labels) - 1
    for i, lab in enumerate(labels):
        x = x0 + w * i / n
        out.append(f'<line x1="{x:.1f}" y1="{y}" x2="{x:.1f}" y2="{y + 5}" stroke="{MUTED}" stroke-opacity="0.6"/>')
        if lab != "":
            out.append(_t(f"{x:.1f}", y + 18, lab, 9.5, DIM, 600, "middle", ls=1))
    if unit:
        out.append(_t(x0 + w, y + 32, unit, 9.5, MUTED, 600, "end", ls=1.5))
    return "".join(out)


def _contours(cx, cy, r0, n, gap, seed=0.0):
    out = []
    for i in range(n):
        r = r0 + i * gap
        pts = []
        for k in range(90):
            t = 2 * math.pi * k / 90
            wob = 1 + 0.08 * math.sin(3 * t + seed + i * 0.6) + 0.045 * math.sin(5 * t - seed * 1.3 + i)
            pts.append(f"{cx + r * wob * 1.2 * math.cos(t):.1f},{cy + r * wob * math.sin(t):.1f}")
        out.append(f'<path d="M{" L".join(pts)} Z"/>')
    return "".join(out)


# ---------------------------------------------------------
# FIG.01 · HOME — percorso GPS + telemetria multicanale
# ---------------------------------------------------------
def _route_points(cx, cy, rx, ry, n=56):
    pts = []
    for i in range(n):
        t = i / (n - 1)
        a = -math.pi / 2 + 2 * math.pi * 0.94 * t
        r = 1 + 0.16 * math.sin(3 * a + 0.6) + 0.08 * math.sin(5 * a + 1.4)
        pts.append((cx + rx * r * math.cos(a), cy + ry * r * math.sin(a)))
    return pts


def _scene_home():
    cx, cy = 330, 292
    pts = _route_points(cx, cy, 200, 118)
    d = _smooth(pts)
    sx, sy = pts[0]
    rel = _smooth([(x - sx, y - sy) for x, y in pts])

    # marcatori al km lungo il percorso
    seg = [math.dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]
    tot = sum(seg)
    kms = []
    for k in range(1, 10):
        target, acc = tot * k / 10, 0.0
        for i, s in enumerate(seg):
            if acc + s >= target:
                f = (target - acc) / s
                p = (pts[i][0] + f * (pts[i + 1][0] - pts[i][0]), pts[i][1] + f * (pts[i + 1][1] - pts[i][1]))
                dx, dy = pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]
                nl = math.hypot(dx, dy) or 1
                nx, ny = -dy / nl, dx / nl
                if nx * (p[0] - cx) + ny * (p[1] - cy) < 0:
                    nx, ny = -nx, -ny
                kms.append(
                    f'<g opacity="1">{_fade_in(0.6 + k * 0.18, 0.3)}'
                    f'<line x1="{p[0] - nx * 7:.1f}" y1="{p[1] - ny * 7:.1f}" x2="{p[0] + nx * 7:.1f}" '
                    f'y2="{p[1] + ny * 7:.1f}" stroke="{INK}" stroke-width="1.5"/>'
                    + _t(f"{p[0] + nx * 20:.1f}", f"{p[1] + ny * 20 + 3:.1f}", f"{k:02d}", 9.5, MUTED, 600, "middle")
                    + '</g>')
                break
            acc += s

    # canali
    x0, w = 692, 468
    pace = _series(5, 70, 282, -0.18, 3.2)
    hr = _series(3, 70, 138, 0.34, 2.4)
    elev = [40 + 22 * math.sin(i / 9) + 10 * math.sin(i / 3.7 + 1) for i in range(70)]
    channels = (_channel(x0, 140, w, 70, 1, "PASSO", "s/km", pace, INK, 0.4)
                + _channel(x0, 245, w, 70, 2, "FREQUENZA CARDIACA", "bpm", hr, ACC, 0.7, "areaA")
                + _channel(x0, 350, w, 70, 3, "QUOTA", "m", elev, INK, 1.0)
                + _x_axis(x0, w, 432, ["0", "", "2", "", "4", "", "6", "", "8", "", "10 km"], "")
                + _cursor(x0, x0 + w, 126, 424, 9, 2.4))

    body = (
        f'<clipPath id="map"><rect x="40" y="112" width="580" height="350"/></clipPath>'
        f'<g clip-path="url(#map)">'
        f'<g fill="none" stroke="{DIM}" stroke-opacity="0.5" stroke-width="1">'
        f'{_contours(240, 240, 20, 9, 24, 0.4)}{_contours(470, 380, 16, 7, 24, 2.1)}</g>'
        f'</g>'
        f'<path d="{d}" fill="none" stroke="{LINE}" stroke-width="9" stroke-linecap="round" stroke-linejoin="round"/>'
        + _draw(d, ACC, 2.4, 2.6, 0.2)
        + "".join(kms)
        + f'<rect x="{sx - 6:.1f}" y="{sy - 6:.1f}" width="12" height="12" fill="{PANEL}" stroke="{INK}" stroke-width="1.6"/>'
        + _t(f"{sx + 14:.1f}", f"{sy - 10:.1f}", "S/F", 10, INK, 700, ls=1.5)
        + f'<g transform="translate({sx:.1f},{sy:.1f})"><g>'
          f'<circle r="12" fill="none" stroke="{ACC}" stroke-opacity="0.45"/>'
          f'<circle r="4" fill="{ACC}" filter="url(#glow)"/>'
          f'<g stroke="{ACC}" stroke-width="1.2"><line x1="-20" y1="0" x2="-8" y2="0"/><line x1="8" y1="0" x2="20" y2="0"/>'
          f'<line x1="0" y1="-20" x2="0" y2="-8"/><line x1="0" y1="8" x2="0" y2="20"/></g>'
          f'<animateMotion dur="16s" begin="2.8s" repeatCount="indefinite" path="{rel}"/></g></g>'
        + f'<g stroke="{MUTED}" stroke-width="1.2" fill="none"><path d="M590,150 L590,124"/><path d="M584,132 L590,124 L596,132"/></g>'
        + _t(590, 166, "N", 10, MUTED, 700, "middle")
        + f'<line x1="645" y1="120" x2="645" y2="450" stroke="{LINE}" stroke-dasharray="3 5"/>'
        + channels
    )
    return _svg(body, 1, "Telemetria di seduta", "GPS · PASSO · FC · QUOTA — FONTE NIKE RUN CLUB")


# ---------------------------------------------------------
# FIG.02 · STATO DI FORMA — profilo pre-seduta (radar)
# ---------------------------------------------------------
def _scene_analisi():
    cx, cy, R = 310, 282, 136
    axes = ["SONNO", "STRESS", "KM 7GG", "LAVORO IERI", "LAVORO PRIMA", "TEMP", "UMIDITÀ", "VENTO"]
    n = len(axes)
    ang = [math.radians(-90 + 360 * i / n) for i in range(n)]

    def P(fr):
        return [(cx + R * f * math.cos(a), cy + R * f * math.sin(a)) for f, a in zip(fr, ang)]

    def pstr(fr):
        return " ".join(f"{x:.1f},{y:.1f}" for x, y in P(fr))

    rings = "".join(f'<polygon points="{pstr([k / 4] * n)}" fill="none" stroke="{LINE}" '
                    f'{_DASH if k != 4 else ""}/>' for k in (1, 2, 3, 4))
    spokes = "".join(f'<line x1="{cx}" y1="{cy}" x2="{x:.1f}" y2="{y:.1f}" stroke="{LINE}"/>' for x, y in P([1] * n))
    labels = ""
    for lab, a in zip(axes, ang):
        lx, ly = cx + (R + 24) * math.cos(a), cy + (R + 24) * math.sin(a) + 4
        anc = "middle" if abs(math.cos(a)) < 0.3 else ("start" if math.cos(a) > 0 else "end")
        labels += _t(f"{lx:.1f}", f"{ly:.1f}", lab, 10, MUTED, 600, anc, ls=1.4)

    mean = [0.55, 0.50, 0.60, 0.50, 0.48, 0.55, 0.50, 0.45]
    shapes = [[0.80, 0.32, 0.70, 0.40, 0.62, 0.48, 0.66, 0.30],
              [0.50, 0.72, 0.45, 0.78, 0.35, 0.82, 0.40, 0.58],
              [0.68, 0.45, 0.84, 0.28, 0.52, 0.62, 0.56, 0.40]]
    cyc = shapes + [shapes[0]]
    spl = ' calcMode="spline" keyTimes="0;0.333;0.667;1" keySplines="0.45 0 0.2 1;0.45 0 0.2 1;0.45 0 0.2 1"'
    poly = (f'<polygon points="{pstr(shapes[0])}" fill="{ACC}" fill-opacity="0.10" stroke="{ACC}" stroke-width="1.8" '
            f'stroke-linejoin="round"><animate attributeName="points" values="{";".join(pstr(s) for s in cyc)}" '
            f'dur="10s" begin="1s" repeatCount="indefinite"{spl}/></polygon>')
    verts = ""
    for i in range(n):
        xs = ";".join(f"{P(s)[i][0]:.1f}" for s in cyc)
        ys = ";".join(f"{P(s)[i][1]:.1f}" for s in cyc)
        x, y = P(shapes[0])[i]
        verts += (f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="{PANEL}" stroke="{ACC}" stroke-width="1.6">'
                  f'<animate attributeName="cx" values="{xs}" dur="10s" begin="1s" repeatCount="indefinite"{spl}/>'
                  f'<animate attributeName="cy" values="{ys}" dur="10s" begin="1s" repeatCount="indefinite"{spl}/></circle>')

    legend = (f'<line x1="40" y1="122" x2="66" y2="122" stroke="{ACC}" stroke-width="1.8"/>'
              + _t(74, 126, "SEDUTA DEL GIORNO", 9.5, INK, 600, ls=1.3)
              + f'<line x1="40" y1="140" x2="66" y2="140" stroke="{MUTED}" stroke-width="1.5" stroke-dasharray="4 4"/>'
              + _t(74, 144, f"MEDIA {N_TRAIN} SEDUTE", 9.5, MUTED, 600, ls=1.3))

    # tabella variabili pre-seduta
    src = {"SONNO": "auto-valutato", "STRESS": "auto-valutato", "KM 7GG": "NRC · 7 gg calendario",
           "LAVORO IERI": "diario", "LAVORO PRIMA": "diario", "TEMP": "Apple Weather",
           "UMIDITÀ": "Apple Weather", "VENTO": "Apple Weather"}
    tx, ty = 640, 128
    tab = (_t(tx, ty, "VARIABILE", 9.5, DIM, 700, ls=2) + _t(tx + 170, ty, "FONTE", 9.5, DIM, 700, ls=2)
           + _t(1160, ty, "LIVELLO", 9.5, DIM, 700, "end", ls=2)
           + f'<line x1="{tx}" y1="{ty + 10}" x2="1160" y2="{ty + 10}" stroke="{MUTED}" stroke-opacity="0.5"/>')
    for i, lab in enumerate(axes):
        y = ty + 38 + i * 37
        lit = round(shapes[0][i] * 10)
        segs = "".join(
            f'<rect x="{1160 - 10 * 13 + k * 13 + 3}" y="{y - 9}" width="10" height="8" '
            f'fill="{ACC if k < lit else LINE}">{_fade_in(0.5 + i * 0.08 + k * 0.03, 0.2) if k < lit else ""}</rect>'
            for k in range(10))
        tab += (_t(tx, y, lab.lower().replace(" ", "_").replace("à", "a"), 12.5, INK, 500)
                + _t(tx + 170, y, src[lab], 11, MUTED, 500)
                + segs
                + f'<line x1="{tx}" y1="{y + 14}" x2="1160" y2="{y + 14}" stroke="{LINE}"/>')

    body = (f'<circle cx="{cx}" cy="{cy}" r="{R + 6}" fill="none" stroke="{LINE}"/>'
            + rings + spokes
            + f'<polygon points="{pstr(mean)}" fill="none" stroke="{MUTED}" stroke-width="1.4" stroke-dasharray="4 4"/>'
            + poly + verts
            + f'<circle cx="{cx}" cy="{cy}" r="3" fill="{INK}"/>'
            + labels + legend
            + f'<line x1="600" y1="120" x2="600" y2="450" stroke="{LINE}" stroke-dasharray="3 5"/>'
            + tab)
    return _svg(body, 2, "Profilo pre-seduta", "CONDIZIONE · CARICO · LAVORO · METEO — PRIMA DELLA CORSA")


# ---------------------------------------------------------
# FIG.03 · STATISTICHE — calendario sedute + cumulata
# ---------------------------------------------------------
_START = _dt.date(2025, 11, 10)
_CUTOFF = _dt.date(2026, 9, 24)
_TEST0 = _dt.date(2026, 9, 30)
_TEST_END = _dt.date(2026, 12, 10)
_MESI = ["GEN", "FEB", "MAR", "APR", "MAG", "GIU", "LUG", "AGO", "SET", "OTT", "NOV", "DIC"]


def _as_date(x):
    if isinstance(x, _dt.datetime):
        return x.date()
    if isinstance(x, _dt.date):
        return x
    if hasattr(x, "to_pydatetime"):
        return x.to_pydatetime().date()
    return _dt.date.fromisoformat(str(x)[:10])


def _default_dates():
    """Date di riempimento (schematiche): 52 + 13 sedute nei periodi reali."""
    r = random.Random(52)
    pool = [_START + _dt.timedelta(d) for d in range(1, (_CUTOFF - _START).days)]
    wts = [3 if d.weekday() in (1, 3, 6) else 1 for d in pool]
    chosen = set()
    while len(chosen) < N_TRAIN - 2:
        chosen.add(r.choices(pool, wts)[0])
    train = sorted(chosen | {_START, _CUTOFF})
    pool2 = [_TEST0 + _dt.timedelta(d) for d in range(1, (_TEST_END - _TEST0).days)]
    ch2 = set()
    while len(ch2) < N_TEST_EXT - 1:
        ch2.add(r.choice(pool2))
    return train, sorted(ch2 | {_TEST0})


def build_stats_svg(train_dates=None, test_dates=None):
    """Passa le date reali (es. df['data']) per avere il calendario vero."""
    if train_dates is None:
        train, test = _default_dates()
    else:
        train = sorted(_as_date(d) for d in train_dates)
        test = sorted(_as_date(d) for d in (test_dates or []))
    alld = train + test
    first = min(alld)
    start = first - _dt.timedelta(first.weekday())
    weeks = (max(alld) - start).days // 7 + 1
    gx0, gy0 = 150, 150
    step = min(16.0, 900 / weeks)
    cell = step - 3
    tset, eset = set(train), set(test)
    order = {d: i for i, d in enumerate(alld)}

    cells, months, prev_m = [], [], None
    for wk in range(weeks):
        x = gx0 + wk * step
        monday = start + _dt.timedelta(7 * wk)
        if monday.month != prev_m:
            months.append(_t(f"{x:.1f}", gy0 - 12, _MESI[monday.month - 1], 9.5, MUTED, 600, ls=1.2))
            months.append(f'<line x1="{x:.1f}" y1="{gy0 - 8}" x2="{x:.1f}" y2="{gy0 - 3}" stroke="{MUTED}" stroke-opacity="0.5"/>')
            prev_m = monday.month
        for dw in range(7):
            day = monday + _dt.timedelta(dw)
            y = gy0 + dw * step
            if day in tset or day in eset:
                c = ACC if day in tset else ACC2
                cells.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{cell:.1f}" height="{cell:.1f}" rx="2" fill="{c}">'
                             f'{_fade_in(0.3 + order[day] * 0.025, 0.25)}</rect>')
            else:
                cells.append(f'<rect x="{x + 0.5:.1f}" y="{y + 0.5:.1f}" width="{cell - 1:.1f}" height="{cell - 1:.1f}" '
                             f'rx="2" fill="none" stroke="{LINE}"/>')
    days = "".join(_t(gx0 - 12, f"{gy0 + i * step + cell - 2:.1f}", lab, 9, DIM, 600, "end")
                   for i, lab in enumerate("LMMGVSD") if i in (0, 2, 4, 6))

    def xd(d):
        return gx0 + (d - start).days / 7 * step + cell / 2

    cut = ""
    if test:
        xc = (xd(max(train)) + xd(min(test))) / 2
        cut = (f'<line x1="{xc:.1f}" y1="{gy0 - 26}" x2="{xc:.1f}" y2="440" stroke="{MUTED}" stroke-dasharray="3 4" stroke-opacity="0.7"/>'
               + _t(f"{xc - 6:.1f}", gy0 - 26, f"CUT-OFF {max(train):%d.%m}", 9, MUTED, 700, "end", ls=1.2))

    # cumulata
    total = len(alld)
    by0, bh = 440, 130
    k = bh / max(total, 1)

    def step_path(dates, c0):
        pts, c = [], c0
        for d in dates:
            x = xd(d)
            pts.append((x, by0 - c * k))
            c += 1
            pts.append((x, by0 - c * k))
        return pts, c

    tp, ct = step_path(train, 0)
    ep, ce = step_path(test, ct)
    yt = "".join(f'<line x1="{gx0}" y1="{by0 - v * k:.1f}" x2="{gx0 + weeks * step:.1f}" y2="{by0 - v * k:.1f}" '
                 f'stroke="{LINE}" stroke-dasharray="2 5"/>' + _t(gx0 - 12, f"{by0 - v * k + 3:.1f}", v, 9, DIM, 600, "end")
                 for v in range(0, total + 1, 20))
    cum = (yt + f'<line x1="{gx0}" y1="{by0}" x2="{gx0 + weeks * step:.1f}" y2="{by0}" stroke="{MUTED}" stroke-opacity="0.5"/>'
           + f'<path d="{_poly(tp)} L{tp[-1][0]:.1f},{by0} L{tp[0][0]:.1f},{by0} Z" fill="url(#areaA)">{_fade_in(1.6, 1)}</path>'
           + _draw(_poly(tp), ACC, 1.8, 2.0, 0.4)
           + f'<circle cx="{tp[-1][0]:.1f}" cy="{tp[-1][1]:.1f}" r="3.5" fill="{ACC}" filter="url(#glow)"/>'
           + _t(f"{tp[-1][0] - 8:.1f}", f"{tp[-1][1] - 10:.1f}", ct, 16, INK, 700, "end")
           + _t(gx0, by0 - bh - 14, "SEDUTE CUMULATE", 9.5, MUTED, 700, ls=1.8))
    if ep:
        cum += (_draw(_poly([tp[-1]] + ep), ACC2, 1.8, 0.8, 2.4)
                + f'<circle cx="{ep[-1][0]:.1f}" cy="{ep[-1][1]:.1f}" r="3.5" fill="{ACC2}" filter="url(#glow)"/>'
                + _t(f"{ep[-1][0] + 10:.1f}", f"{ep[-1][1] + 5:.1f}", ce, 16, INK, 700))

    legend = (f'<rect x="760" y="36" width="9" height="9" rx="2" fill="{ACC}"/>'
              + _t(776, 44, f"TRAINING · VALIDAZIONE  {len(train)}", 10, INK, 600, ls=1.3)
              + f'<rect x="990" y="36" width="9" height="9" rx="2" fill="{ACC2}"/>'
              + _t(1006, 44, f"TEST ESTERNO  {len(test)}", 10, INK, 600, ls=1.3))
    body = "".join(months) + days + "".join(cells) + cut + cum + legend
    return _svg(body, 3, "Calendario delle sedute", "OGNI CELLA = UN GIORNO · NOV 2025 — DIC 2026")


# ---------------------------------------------------------
# FIG.04 · KPI — quattro strumenti per gli indici proprietari
# ---------------------------------------------------------
def _scene_kpi():
    kpis = [("SMA", "STRESS MENTALE", "DELL'ALLENAMENTO", 0.42),
            ("ISLR", "SFORZO LAVORATIVO", "RESIDUO", 0.58),
            ("IITR", "IMPATTO TERMICO", "E RESISTENZA", 0.34),
            ("IDET", "DEGRADAZIONE", "TERMICA", 0.27)]
    out = []
    for n, (name, d1, d2, v) in enumerate(kpis):
        cx, cy, r = 168 + n * 288, 272, 96

        def p(a, rr):
            return cx + rr * math.cos(math.radians(a)), cy + rr * math.sin(math.radians(a))

        a0, a1 = 135, 405
        s, e = p(a0, r), p(a1, r)
        arc = f"M{s[0]:.1f},{s[1]:.1f} A{r},{r} 0 1 1 {e[0]:.1f},{e[1]:.1f}"
        ticks = ""
        for i in range(28):
            a = a0 + i * 10
            major = i % 3 == 0
            q1, q2 = p(a, r + 9), p(a, r + (19 if major else 14))
            ticks += (f'<line x1="{q1[0]:.1f}" y1="{q1[1]:.1f}" x2="{q2[0]:.1f}" y2="{q2[1]:.1f}" '
                      f'stroke="{MUTED if major else DIM}" stroke-width="{1.4 if major else 1}"/>')
        target = a0 + 270 * v
        delay = 0.3 + n * 0.2
        lo, hi_ = p(a0, r + 32), p(a1, r + 32)
        out.append(
            ticks
            + f'<path d="{arc}" fill="none" stroke="{LINE}" stroke-width="6" stroke-linecap="round"/>'
            + f'<path d="{arc}" fill="none" stroke="{ACC}" stroke-width="6" stroke-linecap="round" pathLength="1" '
              f'stroke-dasharray="{v:.3f} 1">{_anim("stroke-dasharray", "0 1", f"{v:.3f} 1", 1.4, delay)}</path>'
            + f'<circle cx="{cx}" cy="{cy}" r="{r - 26}" fill="none" stroke="{LINE}" stroke-dasharray="2 5"/>'
            + f'<g transform="rotate({target:.1f} {cx} {cy})">'
              f'<line x1="{cx - 10}" y1="{cy}" x2="{cx + r - 16}" y2="{cy}" stroke="{INK}" stroke-width="2" stroke-linecap="round"/>'
              f'<animateTransform attributeName="transform" type="rotate" '
              f'values="{a0} {cx} {cy};{a0} {cx} {cy};{target:.1f} {cx} {cy}" keyTimes="0;{delay / (1.4 + delay):.3f};1" '
              f'dur="{1.4 + delay:.2f}s" calcMode="spline" keySplines="0 0 1 1;0.3 0.7 0.2 1" fill="freeze"/></g>'
            + f'<circle cx="{cx}" cy="{cy}" r="7" fill="{PANEL}" stroke="{INK}" stroke-width="1.6"/>'
            + f'<circle cx="{cx}" cy="{cy}" r="2.5" fill="{ACC}"/>'
            + _t(f"{lo[0]:.1f}", f"{lo[1] + 4:.1f}", "MIN", 8.5, DIM, 700, "middle", ls=1)
            + _t(f"{hi_[0]:.1f}", f"{hi_[1] + 4:.1f}", "MAX", 8.5, DIM, 700, "middle", ls=1)
            + _t(cx, cy + 56, name, 26, INK, 700, "middle", ls=2)
            + _t(cx, cy + r + 52, d1, 9.5, MUTED, 600, "middle", ls=1.6)
            + _t(cx, cy + r + 67, d2, 9.5, MUTED, 600, "middle", ls=1.6)
            + _t(cx, 150, f"K{n + 1}", 9.5, ACC, 700, "middle", ls=2)
        )
        if n < 3:
            out.append(f'<line x1="{cx + 144}" y1="160" x2="{cx + 144}" y2="440" stroke="{LINE}" stroke-dasharray="3 5"/>')
    return _svg("".join(out), 4, "Indici RUNAI", "KPI PROPRIETARI · CALCOLATI SUL DATASET PERSONALE")


# ---------------------------------------------------------
# FIG.05 · ML — Random Forest + split temporale
# ---------------------------------------------------------
def _scene_ml():
    out = []
    # feature
    fy = [138 + i * 31 for i in range(len(FEATURES))]
    px = 222
    trees_c = [172, 286, 400]
    rx = 300
    rnd = random.Random(11)
    for f, y in zip(FEATURES, fy):
        out.append(_t(px - 14, y + 4, f, 11.5, INK, 500, "end"))
        for tc in trees_c:
            out.append(f'<path d="M{px},{y} C{px + 40},{y} {rx - 40},{tc} {rx},{tc}" fill="none" stroke="{LINE}"/>')
    for k in range(9):
        y = rnd.choice(fy)
        tc = rnd.choice(trees_c)
        pth = f"M0,0 C40,0 {rx - 40 - px},{tc - y} {rx - px},{tc - y}"
        out.append(f'<g transform="translate({px},{y})"><circle r="2.6" fill="{ACC}" filter="url(#glow)">'
                   f'<animateMotion dur="{rnd.uniform(1.2, 2.0):.2f}s" begin="{rnd.uniform(0, 2.5):.2f}s" '
                   f'repeatCount="indefinite" path="{pth}"/></circle></g>')
    for y in fy:
        out.append(f'<circle cx="{px}" cy="{y}" r="3.5" fill="{PANEL}" stroke="{MUTED}" stroke-width="1.4"/>')
    out.append(_t(px - 14, 116, "FEATURE PRE-SEDUTA", 9.5, MUTED, 700, "end", ls=1.6))
    out.append(_t(rx - 6, 116, "RANDOM FOREST · N ALBERI", 9.5, MUTED, 700, ls=1.6))

    # alberi
    agg = (520, 286)
    for ti, tc in enumerate(trees_c):
        root = (rx, tc)
        kids = [(rx + 58, tc - 28), (rx + 58, tc + 28)]
        leaves = [(rx + 116, tc - 42), (rx + 116, tc - 14), (rx + 116, tc + 14), (rx + 116, tc + 42)]
        hk = ti % 2
        hl = [1, 2, 0][ti]
        hl = hk * 2 + (hl % 2)
        edges = [(root, kids[0]), (root, kids[1]), (kids[0], leaves[0]), (kids[0], leaves[1]),
                 (kids[1], leaves[2]), (kids[1], leaves[3])]
        for a, b in edges:
            out.append(f'<path d="M{a[0]},{a[1]} L{b[0] - 18},{b[1]} L{b[0]},{b[1]}" fill="none" stroke="{MUTED}" stroke-opacity="0.6"/>')
        hp = f"M{root[0]},{root[1]} L{kids[hk][0] - 18},{kids[hk][1]} L{kids[hk][0]},{kids[hk][1]} L{leaves[hl][0] - 18},{leaves[hl][1]} L{leaves[hl][0]},{leaves[hl][1]}"
        out.append(_draw(hp, ACC, 2, 1.0, 0.6 + ti * 0.3))
        for nd in [root] + kids:
            out.append(f'<rect x="{nd[0] - 4}" y="{nd[1] - 4}" width="8" height="8" fill="{PANEL}" stroke="{INK}" stroke-width="1.4"/>')
        for li, lf in enumerate(leaves):
            on = li == hl
            out.append(f'<rect x="{lf[0] - 3.5}" y="{lf[1] - 3.5}" width="7" height="7" '
                       f'fill="{ACC if on else PANEL}" stroke="{ACC if on else MUTED}" stroke-width="1.3"/>')
        lf = leaves[hl]
        out.append(_draw(f"M{lf[0] + 4},{lf[1]} C{lf[0] + 50},{lf[1]} {agg[0] - 60},{agg[1]} {agg[0] - 22},{agg[1]}",
                         ACC, 1.4, 0.7, 1.6 + ti * 0.3, op=0.8))
    out.append(_t(rx + 58, 452, "⋮", 16, DIM, 700, "middle"))
    out.append(f'<circle cx="{agg[0]}" cy="{agg[1]}" r="20" fill="{PANEL}" stroke="{ACC}" stroke-width="1.6"/>'
               + _t(agg[0], agg[1] + 5, "μ", 16, INK, 600, "middle", mono=False)
               + _t(agg[0], agg[1] + 40, "MEDIA", 9, MUTED, 700, "middle", ls=1.5)
               + f'<line x1="{agg[0] + 20}" y1="{agg[1]}" x2="{agg[0] + 50}" y2="{agg[1]}" stroke="{ACC}" stroke-width="1.4"/>'
               + f'<path d="M{agg[0] + 46},{agg[1] - 4} L{agg[0] + 52},{agg[1]} L{agg[0] + 46},{agg[1] + 4}" fill="none" stroke="{ACC}" stroke-width="1.4"/>'
               + f'<rect x="{agg[0] + 56}" y="{agg[1] - 26}" width="92" height="52" fill="{PANEL}" stroke="{INK}" stroke-width="1.4"/>'
               + _t(agg[0] + 102, agg[1] - 4, "PASSO", 12, INK, 700, "middle", ls=1.5)
               + _t(agg[0] + 102, agg[1] + 13, "PREVISTO · s/km", 8.5, MUTED, 600, "middle", ls=0.8))

    # pannello destro: split temporale, augmentation, confronto
    X0 = 720
    out.append(f'<line x1="{X0 - 30}" y1="120" x2="{X0 - 30}" y2="450" stroke="{LINE}" stroke-dasharray="3 5"/>')
    out.append(_t(X0, 132, "SPLIT TEMPORALE", 10, MUTED, 700, ls=1.8))
    stp = 6.4
    n_tr = N_TRAIN - N_TEST_SPLIT
    for i in range(N_TRAIN):
        x = X0 + i * stp
        test = i >= n_tr
        out.append(f'<line x1="{x:.1f}" y1="{168 if test else 172}" x2="{x:.1f}" y2="194" '
                   f'stroke="{ACC if test else INK}" stroke-opacity="{1 if test else 0.55}" stroke-width="2.2">'
                   f'{_fade_in(0.2 + i * 0.02, 0.2)}</line>')
    ex0 = X0 + N_TRAIN * stp + 22
    for i in range(N_TEST_EXT):
        x = ex0 + i * stp
        out.append(f'<line x1="{x:.1f}" y1="168" x2="{x:.1f}" y2="194" stroke="{ACC2}" stroke-width="2.2">'
                   f'{_fade_in(1.3 + i * 0.03, 0.2)}</line>')

    def bracket(xa, xb, lab, c):
        return (f'<path d="M{xa:.1f},202 L{xa:.1f},208 L{xb:.1f},208 L{xb:.1f},202" fill="none" stroke="{c}" stroke-opacity="0.8"/>'
                + _t(f"{(xa + xb) / 2:.1f}", 224, lab, 9, c, 700, "middle", ls=1.2))
    out.append(bracket(X0, X0 + (n_tr - 1) * stp, f"TRAIN · {n_tr}", MUTED))
    out.append(bracket(X0 + n_tr * stp, X0 + (N_TRAIN - 1) * stp, f"TEST · {N_TEST_SPLIT}", ACC))
    out.append(bracket(ex0, ex0 + (N_TEST_EXT - 1) * stp, f"ESTERNO · {N_TEST_EXT}", ACC2))
    out.append(f'<path d="M{X0},242 L{ex0 + N_TEST_EXT * stp:.1f},242" stroke="{MUTED}" stroke-opacity="0.5"/>'
               f'<path d="M{ex0 + N_TEST_EXT * stp - 6:.1f},238 L{ex0 + N_TEST_EXT * stp:.1f},242 L{ex0 + N_TEST_EXT * stp - 6:.1f},246" fill="none" stroke="{MUTED}" stroke-opacity="0.6"/>'
               + _t(X0, 258, "TEMPO →  nessun dato futuro nel training", 9, DIM, 600, ls=0.8))

    out.append(_t(X0, 300, "AUGMENTATION", 10, MUTED, 700, ls=1.8))
    out.append(_t(X0, 322, "jitter gaussiano multivariato", 12, INK, 500))
    out.append(_t(X0, 340, "σ_rel = 0.03 · solo training", 11, MUTED, 500))
    r2 = random.Random(3)
    for i in range(9):
        bx, by = X0 + 260 + (i % 5) * 34, 316 + (i // 5) * 26
        for _ in range(7):
            out.append(f'<circle cx="{bx + r2.gauss(0, 4):.1f}" cy="{by + r2.gauss(0, 4):.1f}" r="1.6" fill="{ACC}" fill-opacity="0.45"/>')
        out.append(f'<circle cx="{bx}" cy="{by}" r="2.6" fill="{INK}"/>')

    out.append(_t(X0, 392, "CONFRONTO", 10, MUTED, 700, ls=1.8))
    out.append(f'<rect x="{X0}" y="404" width="150" height="30" fill="none" stroke="{MUTED}"/>'
               + _t(X0 + 75, 423, "MODELLO BASE", 10, INK, 600, "middle", ls=1.2)
               + _t(X0 + 182, 424, "vs", 11, DIM, 600, "middle")
               + f'<rect x="{X0 + 214}" y="404" width="226" height="30" fill="none" stroke="{ACC}"/>'
               + _t(X0 + 327, 423, "MODELLO CONTESTUALE", 10, ACC, 700, "middle", ls=1.2))
    return _svg("".join(out), 5, "Stima del passo pre-seduta", "RANDOM FOREST · VALIDAZIONE SU SPLIT TEMPORALE")


# ---------------------------------------------------------
# FIG.06 · PIANO — periodizzazione a blocchi
# ---------------------------------------------------------
def _scene_plan():
    load = [42, 48, 54, 38, 50, 56, 62, 44, 58, 64, 70, 50, 68, 74, 52, 34]
    inten = [8, 9, 10, 7, 11, 12, 14, 9, 15, 17, 19, 12, 20, 22, 16, 12]
    x0, x1, base, top = 130, 1090, 420, 150
    st_ = (x1 - x0) / 16
    k = (base - top) / 80
    out = []
    for v in (0, 20, 40, 60, 80):
        y = base - v * k
        out.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" stroke="{LINE}" '
                   f'{_DASH if v else ""}/>')
    tops = []
    for i, v in enumerate(load):
        x = x0 + i * st_ + st_ / 2
        h = v * k
        unload = (i % 4 == 3) or i == 15
        delay = 0.2 + i * 0.06
        out.append(f'<rect x="{x - 13:.1f}" y="{base - h:.1f}" width="26" height="{h:.1f}" fill="#141B23" stroke="{LINE}">'
                   f'{_anim("height", 0, round(h, 1), 0.8, delay)}{_anim("y", base, round(base - h, 1), 0.8, delay)}</rect>')
        out.append(f'<line x1="{x - 13:.1f}" y1="{base - h:.1f}" x2="{x + 13:.1f}" y2="{base - h:.1f}" '
                   f'stroke="{MUTED if unload else ACC}" stroke-width="2.5">'
                   f'{_anim("y1", base, round(base - h, 1), 0.8, delay)}{_anim("y2", base, round(base - h, 1), 0.8, delay)}</line>')
        out.append(_t(f"{x:.1f}", base + 18, f"S{i + 1}", 9, DIM, 600, "middle"))
        tops.append((x, base - h))
    out.append(_draw(_smooth(tops), INK, 1.3, 1.8, 1.2, op=0.6))
    ip = [(x0 + i * st_ + st_ / 2, base - v * k * 2.6) for i, v in enumerate(inten)]
    out.append(f'<path d="{_smooth(ip)}" fill="none" stroke="{ACC2}" stroke-width="1.6" stroke-dasharray="5 5">{_fade_in(1.6, 1)}</path>')

    phases = [(0, 6, "BASE"), (6, 12, "SVILUPPO"), (12, 14, "PICCO"), (14, 16, "TAPER")]
    for a, b, lab in phases:
        xa, xb = x0 + a * st_ + 4, x0 + b * st_ - 4
        out.append(f'<path d="M{xa:.1f},132 L{xa:.1f},126 L{xb:.1f},126 L{xb:.1f},132" fill="none" stroke="{MUTED}" stroke-opacity="0.7"/>'
                   + _t(f"{(xa + xb) / 2:.1f}", 118, lab, 10, INK if lab != "PICCO" else ACC, 700, "middle", ls=2))
    gx = x1 + 34
    out.append(f'<line x1="{gx}" y1="110" x2="{gx}" y2="{base}" stroke="{ACC}" stroke-width="1.4"/>'
               f'<path d="M{gx},110 L{gx + 26},118 L{gx},126 Z" fill="{ACC}"/>'
               + _t(gx, base + 18, "GARA", 9.5, ACC, 700, "middle", ls=1.5))
    out.append(f'<g transform="translate(92,{(base + top) / 2:.0f}) rotate(-90)">{_t(0, 0, "CARICO · U.A.", 9.5, MUTED, 700, "middle", ls=1.8)}</g>')
    out.append(f'<rect x="760" y="36" width="20" height="3" fill="{ACC}"/>' + _t(788, 42, "VOLUME SETTIMANALE", 10, INK, 600, ls=1.3)
               + f'<line x1="960" y1="38" x2="980" y2="38" stroke="{ACC2}" stroke-width="1.6" stroke-dasharray="5 4"/>'
               + _t(988, 42, "QUOTA INTENSITÀ", 10, INK, 600, ls=1.3))
    return _svg("".join(out), 6, "Periodizzazione", "BLOCCHI 3:1 · CARICO E INTENSITÀ VERSO LA GARA")


# ---------------------------------------------------------
# FIG.07 · BIOMECCANICA — pose tracking + canali del ciclo
# ---------------------------------------------------------
def _scene_cv():
    J = dict(head=(448, 92), neck=(436, 132), sh=(432, 150), hip=(398, 268),
             elF=(478, 204), wrF=(524, 176), elB=(382, 200), wrB=(344, 232),
             knF=(470, 322), anF=(440, 398), toF=(474, 404),
             knB=(350, 338), anB=(290, 362), toB=(314, 388))
    chains = [("neck", "sh", "hip"), ("sh", "elF", "wrF"), ("sh", "elB", "wrB"),
              ("hip", "knF", "anF", "toF"), ("hip", "knB", "anB", "toB")]

    def bones(color, width, op=1.0, accent_leg=False):
        s = f'<line x1="{J["head"][0]}" y1="{J["head"][1] + 16}" x2="{J["neck"][0]}" y2="{J["neck"][1]}"/>'
        for ch in chains:
            pts = " ".join(f"{J[k][0]},{J[k][1]}" for k in ch)
            c = ACC if (accent_leg and ch[1] == "knF") else color
            s += f'<polyline points="{pts}" fill="none" stroke="{c}"/>'
        return (f'<g stroke="{color}" stroke-width="{width}" stroke-opacity="{op}" stroke-linecap="round" '
                f'stroke-linejoin="round">{s}<circle cx="{J["head"][0]}" cy="{J["head"][1]}" r="16" fill="none"/></g>')

    def angle_arc(c, a, b, rr, lab, delay):
        v1, v2 = (a[0] - c[0], a[1] - c[1]), (b[0] - c[0], b[1] - c[1])
        n1, n2 = math.hypot(*v1), math.hypot(*v2)
        p1 = (c[0] + rr * v1[0] / n1, c[1] + rr * v1[1] / n1)
        p2 = (c[0] + rr * v2[0] / n2, c[1] + rr * v2[1] / n2)
        cross = v1[0] * v2[1] - v1[1] * v2[0]
        sweep = 1 if cross > 0 else 0
        mid = ((v1[0] / n1 + v2[0] / n2), (v1[1] / n1 + v2[1] / n2))
        ml = math.hypot(*mid) or 1
        lx, ly = c[0] + (rr + 18) * mid[0] / ml, c[1] + (rr + 18) * mid[1] / ml
        return (f'<path d="M{c[0]},{c[1]} L{p1[0]:.1f},{p1[1]:.1f} A{rr},{rr} 0 0 {sweep} {p2[0]:.1f},{p2[1]:.1f} Z" '
                f'fill="{ACC}" fill-opacity="0.12" stroke="none"/>'
                + _draw(f"M{p1[0]:.1f},{p1[1]:.1f} A{rr},{rr} 0 0 {sweep} {p2[0]:.1f},{p2[1]:.1f}", ACC, 1.5, 0.6, delay)
                + _t(f"{lx:.1f}", f"{ly + 4:.1f}", lab, 11, ACC, 700, "middle", mono=False))

    markers = ""
    for kname, (x, y) in J.items():
        if kname == "head":
            continue
        markers += f'<rect x="{x - 4}" y="{y - 4}" width="8" height="8" fill="{PANEL}" stroke="{INK}" stroke-width="1.4"/>'
    tags = ""
    for kname, lab, dx, dy in (("hip", "HIP", -64, -10), ("knF", "KNE", 40, -6), ("anF", "ANK", -58, 6), ("sh", "SHO", -64, -18)):
        x, y = J[kname]
        tags += (f'<line x1="{x + (6 if dx > 0 else -6)}" y1="{y}" x2="{x + dx * 0.6:.0f}" y2="{y + dy}" stroke="{MUTED}" stroke-opacity="0.6"/>'
                 + _t(x + dx, y + dy + 3, lab, 9, MUTED, 700, "start" if dx > 0 else "start", ls=1))

    com = ((J["hip"][0] + J["sh"][0]) / 2, (J["hip"][1] + J["sh"][1]) / 2 + 30)
    bx0, by0, bx1, by1, L = 268, 66, 560, 418, 26
    br = "".join(f'<path d="M{cx_},{cy_ + dy * L} L{cx_},{cy_} L{cx_ + dx * L},{cy_}" fill="none"/>'
                 for cx_, cy_, dx, dy in ((bx0, by0, 1, 1), (bx1, by0, -1, 1), (bx0, by1, 1, -1), (bx1, by1, -1, -1)))

    # pavimento in prospettiva
    fy0, fy1, vx, vy = 424, 462, 430, 330
    floor = []
    for yy in (424, 430, 438, 448, 462):
        floor.append(f'<line x1="60" y1="{yy}" x2="720" y2="{yy}"/>')
    for xb in range(40, 841, 60):
        xt = vx + (xb - vx) * (fy0 - vy) / (fy1 - vy)
        floor.append(f'<line x1="{xb}" y1="{fy1}" x2="{xt:.1f}" y2="{fy0}"/>')

    fig = (f'<g transform="translate(110,18)">'
           + bones(MUTED, 2, 0.10).replace("<g ", '<g transform="translate(-84,0)" ', 1)
           + bones(MUTED, 2, 0.22).replace("<g ", '<g transform="translate(-42,0)" ', 1)
           + bones(INK, 2.2, 0.95, accent_leg=True)
           + angle_arc(J["knF"], J["hip"], J["anF"], 30, "θ₁", 1.0)
           + angle_arc(J["hip"], J["sh"], J["knF"], 36, "θ₂", 1.3)
           + markers + tags
           + f'<g stroke="{ACC2}" stroke-width="1.2"><line x1="{com[0]:.1f}" y1="{com[1]:.1f}" x2="{com[0]:.1f}" y2="404" stroke-dasharray="3 4"/></g>'
           + f'<circle cx="{com[0]:.1f}" cy="{com[1]:.1f}" r="6" fill="none" stroke="{ACC2}" stroke-width="1.5"/>'
           + f'<path d="M{com[0] - 6:.1f},{com[1]:.1f} A6,6 0 0 1 {com[0]:.1f},{com[1] - 6:.1f} L{com[0]:.1f},{com[1]:.1f} Z" fill="{ACC2}"/>'
           + f'<path d="M{com[0] + 6:.1f},{com[1]:.1f} A6,6 0 0 1 {com[0]:.1f},{com[1] + 6:.1f} L{com[0]:.1f},{com[1]:.1f} Z" fill="{ACC2}"/>'
           + _t(f"{com[0] + 12:.1f}", f"{com[1] + 4:.1f}", "CoM", 9.5, ACC2, 700)
           + f'<g stroke="{INK}" stroke-opacity="0.7" stroke-width="1.5">{br}</g>'
           + f'<rect x="{bx0}" y="{by0}" width="{bx1 - bx0}" height="2" fill="url(#sweep)">'
             f'<animate attributeName="y" values="{by0};{by1};{by0}" dur="6s" repeatCount="indefinite"/></rect>'
           + f'<rect x="{bx0}" y="{by0 - 22}" width="120" height="17" fill="{ACC}"/>'
           + _t(bx0 + 60, by0 - 10, "POSE TRACKING", 9, PANEL, 700, "middle", ls=1.2)
           + '</g>')

    # canali del ciclo del passo (2 cicli)
    n = 160
    ts = [i / (n - 1) for i in range(n)]
    knee = [55 + 32 * math.sin(2 * math.pi * 2 * t - 1.2) + 14 * math.sin(4 * math.pi * 2 * t + 0.6) for t in ts]
    osc = [math.sin(2 * math.pi * 4 * t) + 0.12 * math.sin(2 * math.pi * 8 * t) for t in ts]
    gct = [1 if ((t * 4) % 1) < 0.36 else 0 for t in ts]
    x0, w = 790, 370
    ch = (_channel(x0, 140, w, 70, 1, "ANGOLO GINOCCHIO θ₁", "deg", knee, ACC, 0.4, "areaA")
          + _channel(x0, 245, w, 70, 2, "OSCILLAZIONE VERTICALE", "cm", osc, ACC2, 0.7)
          + _channel(x0, 350, w, 70, 3, "CONTATTO A TERRA", "on/off", gct, INK, 1.0, smooth=False)
          + _x_axis(x0, w, 432, ["0%", "", "100%", "", "200%"], "")
          + _cursor(x0, x0 + w, 126, 424, 4, 2.2))

    body = (f'<g stroke="{LINE}" stroke-width="1">{"".join(floor)}</g>'
            + fig
            + f'<line x1="745" y1="120" x2="745" y2="450" stroke="{LINE}" stroke-dasharray="3 5"/>'
            + ch)
    return _svg(body, 7, "Biomeccanica del passo", "POSA · ANGOLI ARTICOLARI · CICLO")


SVG_HOME = _scene_home()
SVG_ANALISI = _scene_analisi()
SVG_STATS = build_stats_svg()
SVG_KPI = _scene_kpi()
SVG_ML = _scene_ml()
SVG_PLAN = _scene_plan()
SVG_CV = _scene_cv()
