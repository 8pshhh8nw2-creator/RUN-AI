import re
import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
import plotly.express as px  # noqa: F401  (tenuto per compatibilità con le altre pagine)
import plotly.graph_objects as go

from utils.sidebar import sidebar_comune
from utils.style import carica_css
from utils.data import genera_dati
from utils.components import header_block, get_svg_url  # noqa: F401
from utils.kpi_engine import calcola_kpi_giornalieri
from utils.ml_engine import (
    get_bundle_classificazione, get_bundle_regressione, get_bundle_cluster,
    stima_rischio_oggi, analisi_completa_oggi, punteggio_rischio_combinato,  # noqa: F401
    PESI_RISCHIO, FEATURE_LABELS_CLASS,
)

st.set_page_config(page_title="Sintesi pre-corsa", layout="wide")
carica_css()


# Funzione di utilità per renderizzare HTML in modo sicuro
def md(text):
    # Rimuove gli spazi iniziali di ogni riga per evitare che
    # Streamlit lo interpreti come un blocco di codice Markdown
    testo_pulito = "\n".join([line.strip() for line in text.split("\n")])
    st.markdown(testo_pulito, unsafe_allow_html=True)


# ---------------------------------------------------------------
# Compatibilità tra versioni di Streamlit: dalla 1.50 il parametro
# use_container_width è deprecato e sostituito da width="stretch".
# ---------------------------------------------------------------
def _versione_streamlit():
    try:
        return tuple(int(x) for x in st.__version__.split(".")[:2])
    except Exception:
        return (0, 0)


_USA_WIDTH = _versione_streamlit() >= (1, 50)


def mostra_grafico(fig, config):
    if _USA_WIDTH:
        st.plotly_chart(fig, width="stretch", config=config)
    else:
        st.plotly_chart(fig, use_container_width=True, config=config)


def bottone_download(**kwargs):
    if _USA_WIDTH:
        st.download_button(width="stretch", **kwargs)
    else:
        st.download_button(use_container_width=True, **kwargs)


def pannello():
    # Contenitore con bordo: sostituisce i <div class='panel'> aperti e chiusi
    # in due st.markdown diversi, che Streamlit non annida (il grafico finiva
    # fuori dal riquadro e restavano box vuoti).
    try:
        return st.container(border=True)
    except TypeError:
        return st.container()


# Inizializzazione sicura dello stato se manca
if 'dati' not in st.session_state or st.session_state.dati is None:
    st.session_state.dati = genera_dati()
if 'analisi_fatta' not in st.session_state:
    st.session_state.analisi_fatta = False
if 'risultati_analisi' not in st.session_state:
    st.session_state.risultati_analisi = {}

# Chiamata sicura alla sidebar con controllo sul risultato
sidebar_result = sidebar_comune()
if sidebar_result and isinstance(sidebar_result, tuple) and len(sidebar_result) == 3:
    df, df_full, filtro_tempo = sidebar_result
else:
    df_full = st.session_state.dati.copy()
    df = df_full
    filtro_tempo = "Ultimi 30 giorni"

header_block(
    "Modulo 05 — Sintesi Operativa",
    "SINTESI PRE-CORSA E REPORT GIORNALIERO",
    "Il quadro di oggi prima di uscire: stima del passo accanto al tuo riferimento storico, i segnali della giornata e tre opzioni. La decisione resta tua.",
    None, "Executive Summary"
)

if not st.session_state.get('analisi_fatta', False):
    st.warning("Completa prima il questionario nella pagina 'ANALISI STATO DI FORMA' per vedere la sintesi di oggi.")
else:
    r = st.session_state.risultati_analisi
    df_base = st.session_state.dati.copy()

    # I singoli bundle sono cache_resource in ml_engine: chiamarli qui non
    # riallena nulla, dà solo accesso ai modelli per disegnare i grafici.
    class_bundle = get_bundle_classificazione(df_base)
    cluster_bundle = get_bundle_cluster(df_base)
    reg_bundle = get_bundle_regressione(df_base)

    analisi_ml = analisi_completa_oggi(
        df_base,
        distanza=r.get('distanza_oggi', 10.0),
        ore_sonno=r.get('ore_sonno', 7.5),
        stress=r.get('stress_lavoro', 5),
        rpe=r.get('rpe_previsto', 5),
    )
    rischio_ml = analisi_ml["componenti"]["random_forest"]
    fattore_ml = analisi_ml["fattore_principale_rf"]

    # =========================================================
    # TOKEN DI DESIGN (High-Tech Sports Theme)
    # =========================================================
    PANEL_BG = "#0D1117"
    PANEL_BD = "#1E2633"
    PANEL_BD_H = "#2A3546"
    TXT_PRIMARY = "#F8F9FA"
    TXT_SECONDARY = "#8B949E"
    TXT_TERTIARY = "#485363"

    C_SONNO = "#2E90FF"
    C_STRESS = "#FF453A"
    C_RPE = "#30D158"
    C_AMBRA = "#FF9F0A"
    C_VIOLA = "#BF5AF2"
    C_NEUTRO = "#1F2733"
    C_ARANCIO = "#FF6B35"

    def badge(colore, testo):
        return f"<span class='status-badge'><span class='status-dot' style='background:{colore};'></span>{testo}</span>"

    def model_glyph(colore, sigla):
        return f"<span class='model-glyph' style='--gc:{colore};'>{sigla}</span>"

    md(f"""
    <style>
    .panel {{
        background: {PANEL_BG}; border: 1px solid {PANEL_BD}; border-radius: 12px;
        padding: 24px; transition: border-color .2s ease, box-shadow .2s ease;
        box-shadow: 0 4px 20px rgba(0,0,0,0.15); overflow: visible;
    }}
    .panel:hover {{ border-color: {PANEL_BD_H}; box-shadow: 0 4px 24px rgba(0,0,0,0.3); }}

    .chart-head {{ display:flex; flex-direction:column; gap:10px; margin-bottom:4px; }}
    .chart-top-rule {{ height: 4px; width: 100%; border-radius: 4px; }}

    .eyebrow {{
        font-family:'JetBrains Mono',monospace; font-size:.7rem; letter-spacing:.12em;
        text-transform:uppercase; color:{TXT_TERTIARY}; margin:0 0 6px 0; font-weight:700;
    }}
    .section-head {{ margin: 12px 0 20px 0; display:flex; align-items:baseline; gap:16px; flex-wrap:wrap; }}
    .section-head h3 {{
        font-family:'Oswald',sans-serif; font-weight:600; color:{TXT_PRIMARY};
        margin:0; font-size:1.4rem; letter-spacing:.02em; text-transform:uppercase;
    }}
    .section-head .sub {{ color:{TXT_SECONDARY}; font-size:.9rem; font-family:'Inter',sans-serif; margin-top:4px; }}
    .section-head .rule {{ flex:1; height:1px; background: linear-gradient(90deg, {PANEL_BD} 0%, transparent 100%); align-self:center; }}

    .proto-banner {{
        display:flex; align-items:center; gap:12px; flex-wrap:wrap;
        border:1px dashed {C_AMBRA}; background: rgba(255,159,10,0.06);
        border-radius:10px; padding:10px 16px; margin: 0 0 18px 0;
        font-family:'Inter',sans-serif; font-size:.88rem; color:{TXT_SECONDARY};
    }}
    .proto-banner strong {{ color:{C_AMBRA}; font-family:'JetBrains Mono',monospace; letter-spacing:.08em; text-transform:uppercase; font-size:.78rem; }}

    .coach-block {{ margin-bottom: 22px; background: rgba(255,255,255,0.02); padding: 16px; border-radius: 8px; border-left: 3px solid var(--block-color); }}
    .coach-block:last-child {{ margin-bottom: 0; }}
    .coach-block .label {{
        font-family:'Oswald',sans-serif; font-size:.9rem; letter-spacing:.05em;
        text-transform:uppercase; margin-bottom:10px; font-weight:600; color: var(--block-color);
    }}
    .coach-block ul {{ margin:0; padding-left:0; list-style:none; }}
    .coach-block li {{
        position:relative; padding-left:18px; margin-bottom:10px; color:{TXT_SECONDARY};
        font-family:'Inter',sans-serif; font-size:.95rem; line-height:1.6;
    }}
    .coach-block li::before {{ content:"▸"; position:absolute; left:0; top:1px; color:var(--block-color); font-size: 1rem; }}

    .split-sheet {{ padding:0; overflow:hidden; border-radius: 12px; }}
    .split-row {{
        display:grid; grid-template-columns: 1.2fr 1fr 1fr 1.6fr;
        align-items:center; padding:18px 24px; border-bottom:1px solid {PANEL_BD}; gap:12px;
    }}
    .split-row:last-child {{ border-bottom:none; }}
    .split-row .sr-label {{ font-family:'Oswald',sans-serif; font-size:1rem; letter-spacing:.02em; text-transform:uppercase; color:{TXT_PRIMARY}; font-weight:500; }}
    .split-row .sr-value {{ font-family:'JetBrains Mono',monospace; font-size:1.6rem; font-weight:700; }}
    .split-row .sr-value .unit {{ font-family:'Inter',sans-serif; font-size:.45em; color:{TXT_SECONDARY}; margin-left:4px; text-transform:uppercase; }}
    .split-row .sr-ref {{ font-family:'JetBrains Mono',monospace; font-size:.85rem; color:{TXT_SECONDARY}; }}
    .split-row .sr-note {{ font-family:'Inter',sans-serif; font-size:.85rem; color:{TXT_SECONDARY}; line-height:1.5; border-left: 1px solid {PANEL_BD}; padding-left: 12px; }}
    .split-head {{
        display:grid; grid-template-columns: 1.2fr 1fr 1fr 1.6fr; padding:12px 24px;
        border-bottom:1px solid {PANEL_BD}; background:#161C24;
    }}
    .split-head span {{ font-family:'JetBrains Mono',monospace; font-size:.65rem; letter-spacing:.12em; text-transform:uppercase; color:{TXT_TERTIARY}; font-weight:700; }}

    .hud-grid {{ display: flex; gap: 20px; align-items: flex-end; margin-bottom: 10px; flex-wrap: wrap; row-gap: 18px; }}
    .hud-stat {{ flex: 1; min-width: 130px; }}
    .hud-stat h2 {{ margin:0; font-family:"Oswald",sans-serif; font-weight:700; font-size:1.8rem; text-transform:uppercase; letter-spacing:.02em; line-height:1; }}

    .lane-chip {{
        background:{PANEL_BG}; border:1px solid {PANEL_BD}; border-radius:10px;
        padding:14px 16px 16px 16px; position:relative; overflow:hidden;
    }}
    .lane-chip::before {{ content:""; position:absolute; left:0; top:0; bottom:0; width:4px; background:var(--zc); }}
    .lane-chip .zt {{ font-family:'JetBrains Mono',monospace; font-size:.68em; letter-spacing:.08em; color:{TXT_TERTIARY}; text-transform:uppercase; font-weight:600; }}
    .lane-chip .zn {{ font-family:'Inter',sans-serif; font-weight:600; color:{TXT_PRIMARY}; margin:6px 0 6px 0; font-size:.95em; }}
    .lane-chip .zd {{ font-family:'Inter',sans-serif; color:{TXT_SECONDARY}; font-size:.85em; line-height:1.4; }}

    .chart-caption {{ border-top: 1px solid {PANEL_BD}; margin-top: 10px; padding-top: 10px; color:{TXT_SECONDARY}; font-family:'Inter',sans-serif; font-size:.9rem; line-height:1.55; }}

    /* ===================== ZONE FC ===================== */
    .zone-card {{
        background: {PANEL_BG}; border: 1px solid {PANEL_BD}; border-radius: 14px;
        overflow: hidden; height: 100%;
        transition: border-color .2s ease, transform .2s ease, box-shadow .2s ease;
        box-shadow: 0 4px 18px rgba(0,0,0,0.15);
    }}
    .zone-card:hover {{ border-color: {PANEL_BD_H}; transform: translateY(-3px); box-shadow: 0 10px 28px rgba(0,0,0,0.32); }}
    .zone-card-top {{ height: 4px; width: 100%; background: var(--zc); }}
    .zone-card-body {{ padding: 20px 20px 22px 20px; }}
    .zone-card-head {{ display:flex; align-items:center; gap:12px; margin-bottom:14px; }}
    .zone-badge {{
        flex-shrink:0; display:flex; align-items:center; justify-content:center;
        width:38px; height:38px; border-radius:50%;
        border:2px solid var(--zc); color:var(--zc);
        background: color-mix(in srgb, var(--zc) 10%, transparent);
        font-family:'JetBrains Mono',monospace; font-weight:700; font-size:1.05rem;
    }}
    .zone-head-txt {{ display:flex; flex-direction:column; gap:3px; }}
    .zone-eyebrow {{ font-family:'JetBrains Mono',monospace; font-size:.68rem; letter-spacing:.1em; text-transform:uppercase; color:{TXT_TERTIARY}; font-weight:700; }}
    .zone-title {{ font-family:'Oswald',sans-serif; font-weight:600; font-size:1.05rem; text-transform:uppercase; letter-spacing:.02em; color:{TXT_PRIMARY}; }}
    .zone-desc {{ font-family:'Inter',sans-serif; color:{TXT_SECONDARY}; font-size:.88rem; line-height:1.6; margin:0; }}

    /* ===================== HERO ===================== */
    @keyframes heroReveal {{
        from {{ opacity: 0; transform: translateY(10px); }}
        to   {{ opacity: 1; transform: translateY(0); }}
    }}
    .hero-panel {{
        background: linear-gradient(135deg, {PANEL_BG} 0%, #131A24 100%);
        border: 1px solid {PANEL_BD}; border-radius: 18px; padding: 34px;
        position: relative; overflow: hidden; animation: heroReveal .6s ease-out;
        box-shadow: 0 8px 30px rgba(0,0,0,0.25);
    }}
    .hero-panel::after {{
        content:""; position:absolute; top:-45%; right:-8%; width:360px; height:360px;
        background: radial-gradient(circle, var(--hero-color) 0%, transparent 70%);
        opacity:.14; pointer-events:none;
    }}
    .hero-grid {{ display:flex; align-items:center; gap:40px; flex-wrap:wrap; position:relative; z-index:1; }}
    .hero-info {{ flex:1; min-width:260px; }}
    .hero-kicker {{ font-family:'JetBrains Mono',monospace; font-size:.72rem; letter-spacing:.14em; text-transform:uppercase; color:{TXT_TERTIARY}; font-weight:700; margin:0 0 8px 0; }}
    .hero-title {{ font-family:'Oswald',sans-serif; font-weight:700; font-size:2.5rem; letter-spacing:.02em; margin:0 0 12px 0; text-transform:uppercase; line-height:1.05; word-break: break-word; }}
    .hero-title .pre {{ display:block; font-size:.42em; color:{TXT_SECONDARY}; letter-spacing:.06em; margin-bottom:6px; }}
    .hero-msg {{ font-family:'Inter',sans-serif; color:{TXT_SECONDARY}; font-size:1.02rem; line-height:1.65; margin:0 0 22px 0; max-width:620px; }}
    .hero-stats {{ display:flex; gap:32px; flex-wrap:wrap; }}
    .hero-stat {{ display:flex; flex-direction:column; }}
    .hero-stat .hs-val {{ font-family:'JetBrains Mono',monospace; font-weight:700; font-size:1.75rem; }}
    .hero-stat .hs-val .unit {{ font-family:'Inter',sans-serif; font-size:.48em; color:{TXT_SECONDARY}; margin-left:3px; text-transform:uppercase; }}
    .hero-stat .hs-label {{ font-family:'Inter',sans-serif; font-size:.78rem; color:{TXT_SECONDARY}; margin-top:5px; }}

    /* ===================== OPZIONI ===================== */
    .opt-card {{
        background:{PANEL_BG}; border:1px solid {PANEL_BD}; border-radius:14px;
        padding:20px 20px 22px 20px; height:100%; position:relative;
    }}
    .opt-card.vicina {{ border-color: var(--oc); box-shadow: 0 0 0 1px var(--oc) inset; }}
    .opt-card .opt-name {{ font-family:'Oswald',sans-serif; font-weight:700; font-size:1.5rem; letter-spacing:.04em; color:var(--oc); margin:0 0 8px 0; }}
    .opt-card .opt-desc {{ font-family:'Inter',sans-serif; font-size:.9rem; line-height:1.6; color:{TXT_SECONDARY}; margin:0; }}
    .opt-card .opt-tag {{
        display:inline-block; margin-bottom:10px; font-family:'JetBrains Mono',monospace; font-size:.65rem;
        letter-spacing:.1em; text-transform:uppercase; font-weight:700; color:var(--oc);
        border:1px solid var(--oc); border-radius:6px; padding:2px 8px;
    }}

    /* ===================== QUADRO PRE-CORSA ===================== */
    .pre-grid {{ display:grid; grid-template-columns: repeat(3, minmax(0,1fr)); gap:14px; }}
    .pre-tile {{ background:{PANEL_BG}; border:1px solid {PANEL_BD}; border-radius:12px; padding:16px 18px; }}
    .pre-tile .pt-label {{ font-family:'JetBrains Mono',monospace; font-size:.66rem; letter-spacing:.12em; text-transform:uppercase; color:{TXT_TERTIARY}; font-weight:700; }}
    .pre-tile .pt-val {{ font-family:'JetBrains Mono',monospace; font-size:1.5rem; font-weight:700; color:{TXT_PRIMARY}; margin:6px 0 4px 0; }}
    .pre-tile .pt-val .unit {{ font-family:'Inter',sans-serif; font-size:.5em; color:{TXT_SECONDARY}; margin-left:4px; text-transform:uppercase; }}
    .pre-tile .pt-ref {{ font-family:'Inter',sans-serif; font-size:.82rem; color:{TXT_SECONDARY}; line-height:1.45; }}

    .value-pill {{ display:inline-flex; align-items:baseline; padding:4px 12px; border-radius:8px; }}
    .row-icon {{ margin-right:9px; font-size:1.05em; }}
    .dot-flag {{ display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:8px; vertical-align:middle; flex-shrink:0; }}
    .mini-caption {{ font-family:'Inter',sans-serif; font-size:.78rem; color:{TXT_TERTIARY}; margin:6px 0 18px 0; line-height:1.5; }}
    .panel-title {{ display:flex; align-items:center; gap:2px; margin:0; font-size:1rem; font-family:'Inter',sans-serif; line-height:1.4; }}

    .status-badge {{ display:inline-flex; align-items:center; }}
    .status-dot {{
        display:inline-block; width:11px; height:11px; border-radius:50%;
        margin-right:9px; vertical-align:middle; flex-shrink:0;
        box-shadow: 0 0 0 3px rgba(255,255,255,0.05);
    }}
    .model-glyph {{
        display:inline-flex; align-items:center; justify-content:center;
        width:40px; height:40px; border-radius:50%; margin-bottom:8px;
        border:2px solid var(--gc); color:var(--gc);
        font-family:'JetBrains Mono',monospace; font-weight:700; font-size:.78rem; letter-spacing:.02em;
    }}

    .hero-msg, .chart-caption, .mini-caption, .sr-note, .zd, .split-row, .split-head {{ overflow-wrap: break-word; }}

    @media (max-width: 900px) {{
        .split-row, .split-head {{ grid-template-columns: 1fr 1fr; row-gap: 6px; }}
        .split-row .sr-note {{ grid-column: 1 / -1; border-left:none; padding-left:0; border-top:1px solid {PANEL_BD}; padding-top:8px; margin-top:4px; }}
        .hero-title {{ font-size: 1.9rem; }}
        .hero-stats {{ gap: 20px; }}
        .pre-grid {{ grid-template-columns: 1fr 1fr; }}
    }}
    </style>
    """)

    def section_head(eyebrow, title, sub=None):
        sub_html = f"<div class='sub'>{sub}</div>" if sub else ""
        md(f"""
        <div class='section-head'>
            <div class='head-txt'>
                <p class='eyebrow'>{eyebrow}</p>
                <h3>{title}</h3>
                {sub_html}
            </div>
            <div class='rule'></div>
        </div>
        """)

    # Etichetta sempre visibile: la dashboard è un prototipo
    PROTO_TXT = ("Prototipo non validato sul campo. Le stime sono un supporto alla decisione "
                 "dell'atleta, non prescrizioni: nessun output decide al posto tuo.")
    md(f"<div class='proto-banner'><strong>Prototipo</strong><span>{PROTO_TXT}</span></div>")

    # =========================================================
    # UTILITÀ DATI
    # =========================================================
    def _trova_colonna(df_src, candidati):
        mappa = {str(c).lower().strip(): c for c in df_src.columns}
        for c in candidati:
            if c.lower() in mappa:
                return mappa[c.lower()]
        return None

    def _val_r(chiavi, default=None):
        for k in chiavi:
            v = r.get(k)
            if v is not None:
                try:
                    return float(v)
                except (TypeError, ValueError):
                    continue
        return default

    def fmt_passo(sec):
        if sec is None or pd.isna(sec):
            return "N/D"
        sec = int(round(float(sec)))
        return f"{sec // 60}:{sec % 60:02d}"

    def fmt_num(v, dec=1, nd="N/D"):
        if v is None or pd.isna(v):
            return nd
        return f"{v:.{dec}f}"

    date_col = next((c for c in df_base.columns if str(c).lower() in ['data', 'date', 'giorno', 'time']), None)
    df_adv = df_base.copy()
    if date_col:
        df_adv['Data_Chart'] = pd.to_datetime(df_adv[date_col], errors='coerce')
    else:
        df_adv['Data_Chart'] = pd.date_range(end=pd.Timestamp.today(), periods=len(df_adv))
    df_adv = df_adv.sort_values('Data_Chart').dropna(subset=['Data_Chart'])

    COL_SONNO = _trova_colonna(df_base, ["Ore Sonno"])
    COL_STRESS = _trova_colonna(df_base, ["Stress Lavoro"])
    COL_DIST = _trova_colonna(df_base, ["Distanza", "Distanza (km)", "Distanza Km", "Km"])
    COL_PASSO = _trova_colonna(df_base, ["Passo", "Passo Medio", "Passo (min/km)", "Ritmo", "Ritmo Medio", "Pace"])
    COL_VEL = _trova_colonna(df_base, ["Velocità", "Velocita", "Velocità Media", "Velocità (km/h)", "Velocita Media"])
    COL_LAVORO = _trova_colonna(df_base, ["Ore Lavoro", "Ore di Lavoro"])
    COL_TEMP = _trova_colonna(df_base, ["Temperatura", "Temperatura (°C)", "Temp"])
    COL_VENTO = _trova_colonna(df_base, ["Vento", "Vento (km/h)", "Velocità Vento"])

    def _passo_in_secondi(df_src):
        """Passo in secondi/km, da colonna passo (mm:ss o minuti decimali) o da velocità."""
        if COL_PASSO:
            raw = df_src[COL_PASSO]
            if pd.api.types.is_numeric_dtype(raw):
                val = pd.to_numeric(raw, errors="coerce").astype(float)
            else:
                def _parse(x):
                    try:
                        if isinstance(x, str) and ":" in x:
                            m, s = x.strip().split(":")[:2]
                            return int(m) * 60 + float(s)
                        return float(x)
                    except Exception:
                        return np.nan
                val = raw.map(_parse).astype(float)
            med = val.median()
            if pd.notna(med) and med < 20:  # minuti decimali → secondi
                val = val * 60
            return val
        if COL_VEL:
            v = pd.to_numeric(df_src[COL_VEL], errors="coerce").astype(float)
            med = v.median()
            if pd.notna(med) and med < 8:  # m/s → km/h
                v = v * 3.6
            return 3600 / v.where(v > 0)
        return None

    # ---- Carico degli ultimi 7 giorni (km), solo dati pre-corsa ----
    carico_oggi = None
    carico_prec_per_giorno = None
    if COL_DIST:
        dist_giorno = pd.Series(
            pd.to_numeric(df_adv[COL_DIST], errors="coerce").fillna(0).values,
            index=df_adv['Data_Chart'].dt.normalize(),
        ).groupby(level=0).sum().sort_index()
        if not dist_giorno.empty:
            dist_giorno = dist_giorno.resample('D').sum()
            # km dei 7 giorni PRIMA di ciascuna data (la corsa del giorno è esclusa)
            carico_prec_per_giorno = dist_giorno.shift(1).rolling(7, min_periods=1).sum().fillna(0)
            carico_oggi = float(dist_giorno.tail(7).sum())
    media_carico_7 = float(carico_prec_per_giorno.mean()) if carico_prec_per_giorno is not None else None

    # =========================================================
    # STIMA DEL PASSO PRE-CORSA (coerente con la tesi)
    # - solo variabili note PRIMA della corsa (niente FC, RPE, durata,
    #   velocità, SMA, IDET: sarebbero leakage)
    # - split cronologico, confronto onesto con due baseline
    # =========================================================
    stima = {
        "disponibile": False, "stima_s": None, "rif_storico_s": None, "ultimo_s": None,
        "mae_media": None, "mae_ultimo": None, "mae_modello": None,
        "n_corse": 0, "n_test": 0, "feature": [], "imputate": [], "runs": None,
        "migliore": None, "motivo": "",
    }
    try:
        passo_s = _passo_in_secondi(df_adv)
        if passo_s is None:
            stima["motivo"] = "Nel dataset non trovo una colonna di passo o velocità."
        else:
            runs = df_adv.copy()
            runs['passo_s'] = passo_s
            if COL_DIST:
                runs = runs[pd.to_numeric(runs[COL_DIST], errors='coerce') > 0]
            runs = runs[runs['passo_s'].between(150, 900)].copy()  # 2:30–15:00 /km
            if carico_prec_per_giorno is not None:
                runs['carico_7gg'] = runs['Data_Chart'].dt.normalize().map(carico_prec_per_giorno).astype(float)
            stima["runs"] = runs
            stima["n_corse"] = len(runs)
            if len(runs) > 0:
                stima["disponibile"] = True
                stima["rif_storico_s"] = float(runs['passo_s'].mean())
                stima["ultimo_s"] = float(runs['passo_s'].iloc[-1])
                stima["stima_s"] = stima["rif_storico_s"]

            mappa_oggi = {
                COL_SONNO: _val_r(['ore_sonno']),
                COL_STRESS: _val_r(['stress_lavoro', 'stress']),
                COL_LAVORO: _val_r(['ore_lavoro', 'ore_di_lavoro']),
                COL_TEMP: _val_r(['temperatura', 'temp', 'temperatura_oggi']),
                COL_VENTO: _val_r(['vento', 'vento_oggi']),
                COL_DIST: _val_r(['distanza_oggi', 'distanza']),
                'carico_7gg': carico_oggi,
            }
            feat = [c for c in [COL_SONNO, COL_STRESS, COL_LAVORO, COL_TEMP, COL_VENTO, COL_DIST, 'carico_7gg']
                    if c and c in runs.columns]
            stima["feature"] = feat

            try:
                from sklearn.linear_model import RidgeCV
                from sklearn.pipeline import make_pipeline
                from sklearn.preprocessing import StandardScaler
                sklearn_ok = True
            except Exception:
                sklearn_ok = False

            dati_m = runs[feat + ['passo_s']].apply(pd.to_numeric, errors='coerce').dropna() if feat else pd.DataFrame()
            if sklearn_ok and len(dati_m) >= 15:
                n_train = int(round(len(dati_m) * 0.77))  # ≈ split 40/12 della tesi
                train, test = dati_m.iloc[:n_train], dati_m.iloc[n_train:]
                if len(test) >= 3:
                    modello = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30)))
                    modello.fit(train[feat], train['passo_s'])
                    pred_test = modello.predict(test[feat])
                    y_test = test['passo_s'].values
                    stima["mae_modello"] = float(np.mean(np.abs(y_test - pred_test)))
                    stima["mae_media"] = float(np.mean(np.abs(y_test - train['passo_s'].mean())))
                    precedente = dati_m['passo_s'].shift(1).iloc[n_train:].values
                    stima["mae_ultimo"] = float(np.mean(np.abs(y_test - precedente)))
                    stima["n_test"] = len(test)
                    # Il modello "vince" solo se batte la baseline migliore di almeno 1 s/km
                    base_migliore = "Media storica" if stima["mae_media"] <= stima["mae_ultimo"] else "Ultimo passo"
                    mae_base = min(stima["mae_media"], stima["mae_ultimo"])
                    stima["migliore"] = "Modello contestuale" if stima["mae_modello"] < mae_base - 1 else base_migliore

                    # Rifit su tutto lo storico per la stima di oggi
                    modello.fit(dati_m[feat], dati_m['passo_s'])
                    x_oggi = {}
                    for c in feat:
                        v = mappa_oggi.get(c)
                        if v is None or pd.isna(v):
                            v = float(dati_m[c].mean())
                            stima["imputate"].append(c)
                        x_oggi[c] = v
                    stima["pred_modello_s"] = float(modello.predict(pd.DataFrame([x_oggi])[feat])[0])
                    # La stima mostrata è quella del metodo con l'errore più basso sul tuo storico
                    stima["stima_s"] = {"Modello contestuale": stima["pred_modello_s"],
                                        "Media storica": stima["rif_storico_s"],
                                        "Ultimo passo": stima["ultimo_s"]}[stima["migliore"]]
            elif not sklearn_ok:
                stima["motivo"] = "scikit-learn non disponibile: mostro solo le baseline."
            else:
                stima["motivo"] = "Servono almeno 15 corse complete per stimare e validare il modello."
    except Exception as e:  # la pagina non deve mai cadere per la stima
        stima["motivo"] = f"Stima non disponibile ({type(e).__name__})."

    # Banda di incertezza: errore medio del metodo usato per la stima
    banda_s = {"Modello contestuale": stima["mae_modello"], "Media storica": stima["mae_media"],
               "Ultimo passo": stima["mae_ultimo"]}.get(stima["migliore"])
    delta_s = (stima["stima_s"] - stima["rif_storico_s"]) if stima["stima_s"] is not None and stima["rif_storico_s"] is not None else None

    # =========================================================
    # INDICE DI ATTENZIONE (ex "rischio") E OPZIONE PIÙ VICINA
    # =========================================================
    ore_s = r.get('ore_sonno', 7.5)
    stress_oggi = r.get('stress_lavoro', 5)
    rpe_prev = r.get('rpe_previsto', 5)

    risk_score_euristico = min(100,
        (40 if ore_s < 6 else 25 if ore_s < 6.5 else 10) +
        (35 if stress_oggi >= 8 else 20 if stress_oggi >= 6 else 5) +
        (30 if rpe_prev >= 8 else 15 if rpe_prev >= 6 else 5) +
        (20 if ore_s < 6.5 and stress_oggi >= 7 and rpe_prev >= 7 else 0)
    )
    # Media pesata dei modelli del modulo ML + regole (PESI_RISCHIO in ml_engine.py)
    risk_score = punteggio_rischio_combinato(analisi_ml["componenti"], risk_score_euristico)

    recovery_score = max(0, 100 - abs(ore_s - 7.5) * 13.33)
    sma = (stress_oggi * rpe_prev) / ore_s if ore_s > 0 else 0

    try:
        kpi_oggi = calcola_kpi_giornalieri(r)
    except Exception:
        kpi_oggi = {"SMA": sma, "ISLR": None, "IITR": None, "IDET": None}
    islr_val = kpi_oggi.get("ISLR")
    iitr_val = kpi_oggi.get("IITR")
    idet_val = kpi_oggi.get("IDET")

    distanza_target = r.get('distanza_oggi', 10.0)

    OPZIONI = {
        "CONFERMA": {
            "colore": C_RPE,
            "desc": f"Esci con il piano previsto ({distanza_target:g} km). Usa la stima del passo come riferimento, non come obiettivo da inseguire.",
        },
        "RICONSIDERA": {
            "colore": C_AMBRA,
            "desc": "Tieni la seduta ma decidi tu cosa rivedere: ritmo, percorso o durata. Il sistema non impone tagli o percentuali.",
        },
        "RINVIA": {
            "colore": C_STRESS,
            "desc": "Sposti la seduta a un altro giorno. Rinviare è una scelta legittima, non un fallimento del piano.",
        },
    }

    if risk_score < 25:
        tit, liv = "CONFERMA", "basso"
    elif risk_score < 60:
        tit, liv = "RICONSIDERA", "medio"
    else:
        tit, liv = "RINVIA", "alto"
    col = OPZIONI[tit]["colore"]

    cadenza_target = "la tua cadenza abituale" if liv != "alto" else "una cadenza comoda, senza forzare"
    zona_consigliata = ("la corsia bassa o media del tuo storico" if liv == "basso"
                        else "la corsia bassa del tuo storico" if liv == "medio"
                        else "solo mobilità o camminata, se scegli di muoverti comunque")

    hero_messaggi = {
        "CONFERMA": "Sonno, stress e carico recente non si discostano in modo marcato dal tuo storico.",
        "RICONSIDERA": "Alcuni segnali di oggi si discostano dal tuo storico: può valere la pena rivedere il piano prima di uscire.",
        "RINVIA": "Più segnali insieme si discostano dal tuo storico: rinviare la seduta è un'opzione da prendere in considerazione.",
    }
    hero_msg = (hero_messaggi[tit]
                + f" Nel modulo esplorativo il segnale che pesa di più oggi è: <strong>{fattore_ml}</strong>."
                + " La scelta tra le tre opzioni resta tua.")
    scarto = abs(rischio_ml - risk_score_euristico)
    nota_coerenza = (
        "Modello esplorativo e regole sono allineati."
        if scarto < 15 else
        "Modello esplorativo e regole oggi non sono del tutto allineati: considera il dato con più cautela."
    )

    # =========================================================
    # GRAFICI SVG (telemetria e gauge)
    # =========================================================
    def disegna_telemetria_rischio(score):
        svg_width, svg_height = 800, 100
        bars = 60
        gap = 2
        bar_w = (svg_width - (bars * gap)) / bars
        elements = []
        for i in range(bars):
            x = i * (bar_w + gap)
            progression = i / bars
            h = 15 + (progression ** 2.5) * (svg_height - 15)
            y = svg_height - h
            threshold_pct = (i / bars) * 100
            is_active = threshold_pct <= score
            bar_col = C_RPE if threshold_pct < 25 else C_AMBRA if threshold_pct < 60 else C_STRESS
            fill = bar_col if is_active else C_NEUTRO
            opacity = "1.0" if is_active else "0.3"
            elements.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{h:.1f}" fill="{fill}" opacity="{opacity}" rx="2"/>')
        marker_x = min(max(score, 3), 97) / 100 * svg_width
        return f"""
        <svg viewBox="0 -28 {svg_width} {svg_height + 53}" xmlns="http://www.w3.org/2000/svg" style="width:100%; height:auto; display:block;">
            <line x1="0" y1="{svg_height}" x2="{svg_width}" y2="{svg_height}" stroke="{TXT_TERTIARY}" stroke-width="1" stroke-dasharray="4 4" opacity="0.5"/>
            {"".join(elements)}
            <g transform="translate({marker_x:.1f}, 0)">
                <line x1="0" y1="0" x2="0" y2="{svg_height + 10}" stroke="{TXT_PRIMARY}" stroke-width="2" />
                <polygon points="-6,{svg_height + 10} 6,{svg_height + 10} 0,{svg_height + 18}" fill="{TXT_PRIMARY}" />
                <rect x="-24" y="-20" width="48" height="20" rx="4" fill="{TXT_PRIMARY}" />
                <text x="0" y="-6" font-family="JetBrains Mono, monospace" font-size="12" font-weight="bold" fill="{PANEL_BG}" text-anchor="middle">{int(score)}%</text>
            </g>
            <text x="0" y="{svg_height + 15}" font-family="JetBrains Mono, monospace" font-size="10" fill="{C_RPE}" opacity="0.8">BASSO (0-25)</text>
            <text x="{svg_width / 2}" y="{svg_height + 15}" font-family="JetBrains Mono, monospace" font-size="10" fill="{C_AMBRA}" text-anchor="middle" opacity="0.8">MEDIO (26-59)</text>
            <text x="{svg_width}" y="{svg_height + 15}" font-family="JetBrains Mono, monospace" font-size="10" fill="{C_STRESS}" text-anchor="end" opacity="0.8">ALTO (60-100)</text>
        </svg>
        """

    def disegna_gauge_circolare(score, color, size=210, label="ATTENZIONE %", mostra_percento=False):
        radius = 82 if size >= 200 else size * 0.39
        stroke_width = 15 if size >= 200 else 12
        center = size / 2
        circumference = 2 * 3.14159265 * radius
        offset = circumference * (1 - min(max(score, 0), 100) / 100)
        font_big = 44 if size >= 200 else 32
        return f"""
        <svg width="{size}" height="{size}" viewBox="0 0 {size} {size}" xmlns="http://www.w3.org/2000/svg" style="display:block;">
            <circle cx="{center}" cy="{center}" r="{radius:.1f}" fill="none" stroke="{C_NEUTRO}" stroke-width="{stroke_width}"/>
            <circle cx="{center}" cy="{center}" r="{radius:.1f}" fill="none" stroke="{color}" stroke-width="{stroke_width}"
                stroke-linecap="round" stroke-dasharray="{circumference:.2f}" stroke-dashoffset="{offset:.2f}"
                transform="rotate(-90 {center} {center})"/>
            <text x="{center}" y="{center - 4}" text-anchor="middle" font-family="Oswald, sans-serif" font-size="{font_big}" font-weight="700" fill="{TXT_PRIMARY}">{int(score)}{"%" if mostra_percento else ""}</text>
            <text x="{center}" y="{center + 22}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="11" letter-spacing="2" fill="{TXT_SECONDARY}">{label}</text>
        </svg>
        """

    radar_svg = disegna_telemetria_rischio(risk_score)
    gauge_svg = disegna_gauge_circolare(risk_score, col)

    def embed_svg(svg_code, height, extra_padding=6):
        components.html(f"""
        <html>
        <head>
        <style>
            html, body {{ margin:0; padding:0; background:transparent; height:100%; overflow:visible; }}
            .svg-wrap {{
                display:flex; align-items:center; justify-content:center;
                width:100%; height:100%; background:transparent;
                padding:{extra_padding}px; box-sizing:border-box; overflow:visible;
            }}
            .svg-wrap svg {{ max-width:100%; max-height:100%; width:auto; height:auto; overflow:visible; }}
        </style>
        </head>
        <body>
            <div class="svg-wrap">{svg_code}</div>
        </body>
        </html>
        """, height=height + 14, scrolling=False)

    # =========================================================
    # HERO — IL PRIMO COLPO D'OCCHIO
    # =========================================================
    if delta_s is None:
        delta_txt = ""
    elif abs(delta_s) < 3:
        delta_txt = "in linea con il tuo storico"
    else:
        delta_txt = f"{abs(delta_s):.0f} s/km {'più lento' if delta_s > 0 else 'più veloce'} del tuo storico"

    md(f"""
    <div class='hero-panel' style='--hero-color:{col};'>
        <div class='hero-grid'>
            <div class='hero-info'>
                <p class='hero-kicker'>Sintesi pre-corsa · la decisione resta tua</p>
                <h1 class='hero-title' style='color:{col};'><span class='pre'>I segnali di oggi sono più vicini a</span>{tit}</h1>
                <p class='hero-msg'>{hero_msg}</p>
                <div class='hero-stats'>
                    <div class='hero-stat'>
                        <span class='hs-val' style='color:{TXT_PRIMARY};'>{fmt_passo(stima["stima_s"])}<span class='unit'>/km</span></span>
                        <span class='hs-label'>Passo stimato oggi{(" · " + delta_txt) if delta_txt else ""}</span>
                    </div>
                    <div class='hero-stat'>
                        <span class='hs-val' style='color:{C_SONNO};'>{fmt_passo(stima["rif_storico_s"])}<span class='unit'>/km</span></span>
                        <span class='hs-label'>Riferimento storico (media corse)</span>
                    </div>
                    <div class='hero-stat'>
                        <span class='hs-val' style='color:{C_AMBRA};'>{distanza_target:g}<span class='unit'>km</span></span>
                        <span class='hs-label'>Distanza pianificata da te</span>
                    </div>
                </div>
            </div>
        </div>
    </div>
    """)

    md("<div style='height:18px;'></div>")

    # =========================================================
    # LE TRE OPZIONI (nessuna è una prescrizione)
    # =========================================================
    section_head("Decisione dell'atleta", "Le tre opzioni di oggi",
                 "Il sistema evidenzia l'opzione più vicina ai segnali, ma non sceglie per te: conosci il tuo corpo e il tuo contesto meglio di qualsiasi modello.")
    oc1, oc2, oc3 = st.columns(3)
    for col_widget, (nome_o, info_o) in zip([oc1, oc2, oc3], OPZIONI.items()):
        vicina = nome_o == tit
        tag = "<span class='opt-tag'>Più vicina ai segnali</span>" if vicina else "<span class='opt-tag' style='opacity:.0;'>·</span>"
        col_widget.markdown(f"""
        <div class='opt-card{" vicina" if vicina else ""}' style='--oc:{info_o["colore"]};'>
            {tag}
            <p class='opt-name'>{nome_o}</p>
            <p class='opt-desc'>{info_o["desc"]}</p>
        </div>
        """, unsafe_allow_html=True)

    md("<div style='height:30px;'></div>")

    # =========================================================
    # PREPARAZIONE GRAFICI E STILI COMUNI
    # =========================================================
    CHART_HEIGHT = 280
    layout_base = dict(
        paper_bgcolor=PANEL_BG, plot_bgcolor=PANEL_BG,
        font=dict(color=TXT_SECONDARY, family="Inter, sans-serif", size=11),
        margin=dict(l=38, r=16, t=10, b=32),
        height=CHART_HEIGHT,
        showlegend=False,
        hoverlabel=dict(bgcolor="#1A2233", font_size=12, font_family="Inter, sans-serif", bordercolor=PANEL_BD),
    )
    axis_style = dict(gridcolor=PANEL_BD, zerolinecolor=PANEL_BD, linecolor=PANEL_BD)
    config_pulita = {'displayModeBar': False}

    media_sonno_90 = df_base[COL_SONNO].mean() if COL_SONNO else 7.0
    media_stress_90 = df_base[COL_STRESS].mean() if COL_STRESS else 5.0

    figs_per_export = []
    insights_export = []

    def chart_card(container, titolo, fig, spiegazione, rule_color=C_NEUTRO):
        fig.update_xaxes(**axis_style)
        fig.update_yaxes(**axis_style)
        with container:
            with pannello():
                md(f"""
                <div class='chart-head'>
                    <div class='chart-top-rule' style='background:{rule_color};'></div>
                    <p class='panel-title' style='color:{TXT_PRIMARY}; font-weight:600;'>
                        <span class='dot-flag' style='background:{rule_color};'></span>{titolo}
                    </p>
                </div>
                """)
                mostra_grafico(fig, config_pulita)
                md(f"<div class='chart-caption'><strong>Cosa significa questo grafico?</strong><br>{spiegazione}</div>")
        figs_per_export.append(fig)
        insights_export.append((titolo, spiegazione))

    def _allinea(valori, df_src):
        # Se un modello ha scartato righe (es. NaN), allinea sulle ultime n
        v = np.asarray(valori, dtype=float)
        if len(v) == len(df_src):
            return df_src.assign(_v=v)
        n = min(len(v), len(df_src))
        return df_src.tail(n).assign(_v=v[-n:]) if n > 0 else df_src.head(0).assign(_v=[])

    # =========================================================
    # QUADRO PRE-CORSA: stima vs storico + contesto della giornata
    # =========================================================
    section_head("Prima di correre", "Il quadro pre-corsa",
                 "Solo dati noti prima di uscire: carico recente, sonno, stress, lavoro e meteo. FC, RPE reale, durata e velocità non entrano nella stima (sarebbero informazioni del dopo).")

    ore_lavoro_oggi = _val_r(['ore_lavoro', 'ore_di_lavoro'])
    temp_oggi = _val_r(['temperatura', 'temp', 'temperatura_oggi'])
    vento_oggi = _val_r(['vento', 'vento_oggi'])
    media_lavoro = df_base[COL_LAVORO].mean() if COL_LAVORO else None
    media_temp = df_base[COL_TEMP].mean() if COL_TEMP else None

    meteo_val = "N/D"
    if temp_oggi is not None:
        meteo_val = f"{temp_oggi:.0f}<span class='unit'>°C</span>"
        if vento_oggi is not None:
            meteo_val += f" · {vento_oggi:.0f}<span class='unit'>km/h</span>"

    tiles = [
        ("Carico ultimi 7 giorni", f"{fmt_num(carico_oggi)}<span class='unit'>km</span>",
         f"Media storica su 7 giorni: {fmt_num(media_carico_7)} km" if media_carico_7 is not None else "Colonna distanza non trovata"),
        ("Sonno", f"{ore_s:.1f}<span class='unit'>h</span>", f"Media storica: {fmt_num(media_sonno_90)} h"),
        ("Stress", f"{stress_oggi}<span class='unit'>/10</span>", f"Media storica: {fmt_num(media_stress_90)}/10"),
        ("Ore di lavoro", f"{fmt_num(ore_lavoro_oggi)}<span class='unit'>h</span>",
         f"Media storica: {fmt_num(media_lavoro)} h" if media_lavoro is not None else "Dato non presente nello storico"),
        ("Meteo", meteo_val,
         f"Temperatura media storica: {fmt_num(media_temp, 0)} °C" if media_temp is not None else "Dato non presente nello storico"),
        ("Sforzo che prevedi", f"{rpe_prev}<span class='unit'>/10</span>",
         "Dichiarato da te prima di uscire (non è l'RPE misurato dopo la corsa)"),
    ]
    tiles_html = "".join(
        f"<div class='pre-tile'><div class='pt-label'>{lab}</div><div class='pt-val'>{val}</div><div class='pt-ref'>{ref}</div></div>"
        for lab, val, ref in tiles
    )
    md(f"<div class='pre-grid'>{tiles_html}</div>")
    md("<div style='height:18px;'></div>")

    # ---- Grafico: passo delle ultime corse, riferimento storico e stima di oggi ----
    if stima["disponibile"] and stima["runs"] is not None and len(stima["runs"]) > 1:
        ultime = stima["runs"].tail(30)
        oggi_x = max(pd.Timestamp.today().normalize(), ultime['Data_Chart'].iloc[-1] + pd.Timedelta(days=1))
        fig_passo = go.Figure()
        fig_passo.add_trace(go.Scatter(
            x=ultime['Data_Chart'], y=ultime['passo_s'], mode='lines+markers',
            line=dict(color=TXT_SECONDARY, width=2), marker=dict(size=5, color=TXT_SECONDARY),
            customdata=[fmt_passo(v) for v in ultime['passo_s']],
            hovertemplate="%{x|%d/%m}: %{customdata} /km<extra></extra>",
        ))
        fig_passo.add_hline(
            y=stima["rif_storico_s"], line_dash="dot", line_color=C_SONNO, line_width=2,
            annotation_text=f"Storico {fmt_passo(stima['rif_storico_s'])}", annotation_font_color=C_SONNO,
            annotation_position="bottom left", annotation_font_size=11,
        )
        err = [banda_s] if banda_s is not None else None
        fig_passo.add_trace(go.Scatter(
            x=[oggi_x], y=[stima["stima_s"]], mode='markers+text',
            marker=dict(color=col, size=13, symbol='diamond', line=dict(width=2, color=TXT_PRIMARY)),
            error_y=dict(type='data', array=err, color=col, thickness=2, width=6) if err else None,
            text=[f"Oggi {fmt_passo(stima['stima_s'])}"], textposition="top center",
            textfont=dict(color=TXT_PRIMARY, size=11, family="JetBrains Mono, monospace"),
            hoverinfo='skip',
        ))
        y_all = list(ultime['passo_s']) + [stima["stima_s"] + (banda_s or 0), stima["stima_s"] - (banda_s or 0)]
        y_min, y_max = min(y_all) - 10, max(y_all) + 10
        tick_vals = list(range(int(y_min // 15 * 15), int(y_max) + 15, 15))
        fig_passo.update_layout(**layout_base)
        fig_passo.update_layout(yaxis=dict(
            title="Passo (min/km) · più in alto = più veloce", autorange="reversed",
            tickvals=tick_vals, ticktext=[fmt_passo(v) for v in tick_vals],
        ))

        if stima["mae_modello"] is not None:
            confronto = (f"Sul tuo storico (ultime {stima['n_test']} corse, split cronologico) l'errore medio è: "
                         f"media storica <strong>{stima['mae_media']:.0f} s/km</strong>, "
                         f"ultimo passo <strong>{stima['mae_ultimo']:.0f} s/km</strong>, "
                         f"modello contestuale <strong>{stima['mae_modello']:.0f} s/km</strong>. ")
            if stima["migliore"] != "Modello contestuale":
                confronto += (f"Il modello non batte le baseline, come nella tesi: la stima di oggi usa quindi "
                              f"<strong>{stima['migliore'].lower()}</strong> (modello contestuale: {fmt_passo(stima.get('pred_modello_s'))} /km, solo indicativo).")
            else:
                confronto += "Qui il modello contestuale fa meglio delle baseline ed è lui a dare la stima, ma con pochi dati il margine va letto con prudenza."
        else:
            confronto = f"Stima = media storica. {stima['motivo']}"
        if stima["imputate"]:
            confronto += f" Dati di oggi non inseriti (sostituiti con la media storica): {', '.join(str(c) for c in stima['imputate'])}."
        passo_txt = (f"La linea grigia sono le tue ultime corse, la linea blu il tuo passo medio storico. "
                     f"Il rombo è la stima di oggi con la sua banda d'errore. {confronto}")
        chart_card(st.container(), "Passo stimato oggi vs riferimento storico", fig_passo, passo_txt, col)
    else:
        st.info(f"Stima del passo non disponibile. {stima['motivo']}")

    md("<div style='height:24px;'></div>")

    # =========================================================
    # INDICE DI ATTENZIONE (gauge + telemetria)
    # =========================================================
    section_head("Segnali della giornata", "Indice di attenzione",
                 "Non è una probabilità di infortunio: misura quanto i segnali di oggi si discostano dal tuo storico.")
    md(f"""
    <div class='mini-caption' style='margin-top:0; margin-bottom:14px;'>
        Dal modulo ML esplorativo: <strong style='color:{TXT_PRIMARY}'>{rischio_ml:.0f}%</strong> ·
        Dalle regole su sonno, stress e sforzo previsto: <strong style='color:{TXT_PRIMARY}'>{risk_score_euristico:.0f}%</strong> ·
        {nota_coerenza}
    </div>
    """)
    gc1, gc2 = st.columns([1, 2.2])
    with gc1:
        embed_svg(gauge_svg, height=245, extra_padding=8)
    with gc2:
        md("<p class='eyebrow' style='margin-top:6px;'>Dettaglio delle soglie</p>")
        md("<p class='mini-caption'>Più il cursore bianco è a destra, più segnali si discostano dal tuo storico.</p>")
        embed_svg(radar_svg, height=185, extra_padding=10)

    md("<div style='height:24px;'></div>")

    # =========================================================
    # SPLIT SHEET (Cronometraggio)
    # =========================================================
    sonno_delta_txt = f"{'+' if (ore_s - 7.5) >= 0 else ''}{ore_s - 7.5:.1f}h rispetto alle 7.5h di riferimento"

    section_head("Numeri chiave", "I 6 indicatori di oggi", "Ogni riga ti dice cosa significa il numero. Gli indicatori calcolati dopo la corsa sono solo descrittivi.")

    def _v(x):
        return f"{x:.1f}" if x is not None and not pd.isna(x) else "N/D"

    md(f"""
    <div class='panel split-sheet'>
        <div class='split-head'>
            <span>Indicatore</span><span>Valore</span><span>Riferimento</span><span>Cosa significa</span>
        </div>
        <div class='split-row'>
            <div class='sr-label'><span class='row-icon'></span>Distanza pianificata</div>
            <div class='sr-value'><span class='value-pill' style='color:{TXT_PRIMARY}; background:{TXT_PRIMARY}14;'>{distanza_target:g}<span class='unit'>km</span></span></div>
            <div class='sr-ref'>Scelta da te</div>
            <div class='sr-note'>La dashboard non riduce la distanza in automatico: se scegli RICONSIDERA, sei tu a decidere cosa cambiare.</div>
        </div>
        <div class='split-row'>
            <div class='sr-label'><span class='row-icon'></span>Indice sonno</div>
            <div class='sr-value'><span class='value-pill' style='color:{C_SONNO}; background:{C_SONNO}14;'>{recovery_score:.0f}<span class='unit'>%</span></span></div>
            <div class='sr-ref'>Base: {ore_s:.1f}h di sonno</div>
            <div class='sr-note'>{sonno_delta_txt}. Misura solo la distanza dalle 7.5h, non il recupero fisiologico.</div>
        </div>
        <div class='split-row'>
            <div class='sr-label'><span class='row-icon'></span>Carico Mentale (SMA)</div>
            <div class='sr-value'><span class='value-pill' style='color:{C_AMBRA}; background:{C_AMBRA}14;'>{sma:.1f}</span></div>
            <div class='sr-ref'>(Stress × Sforzo previsto) / Sonno</div>
            <div class='sr-note'>Quanto sei "carico" tra testa e corpo. KPI descrittivo: non entra nella stima del passo.</div>
        </div>
        <div class='split-row'>
            <div class='sr-label'><span class='row-icon'></span>Sforzo Lavorativo (ISLR)</div>
            <div class='sr-value'><span class='value-pill' style='color:{C_STRESS}; background:{C_STRESS}14;'>{_v(islr_val)}</span></div>
            <div class='sr-ref'>(Ore Lavoro × Stress) / Distanza</div>
            <div class='sr-note'>Quanto il lavoro "ruba" energie alla corsa. Sopra 6.3 lo stress da lavoro sta pesando molto sulla seduta.</div>
        </div>
        <div class='split-row'>
            <div class='sr-label'><span class='row-icon'></span>Impatto Termico (IITR)</div>
            <div class='sr-value'><span class='value-pill' style='color:{TXT_PRIMARY}; background:{TXT_PRIMARY}14;'>{_v(iitr_val)}</span></div>
            <div class='sr-ref'>(Temperatura × Vento) / Distanza</div>
            <div class='sr-note'>Quanto il meteo di oggi (caldo, vento) rende la corsa più dura. Più alto il numero, più è normale andare più piano.</div>
        </div>
        <div class='split-row'>
            <div class='sr-label'><span class='row-icon'></span>Degradazione Termica (IDET)</div>
            <div class='sr-value'><span class='value-pill' style='color:{C_VIOLA}; background:{C_VIOLA}14;'>{_v(idet_val)}</span></div>
            <div class='sr-ref'>(FC Media × Temperatura) / Velocità</div>
            <div class='sr-note'>Si calcola dopo la corsa (usa FC e velocità): serve a rileggere la seduta, non entra nella stima pre-corsa.</div>
        </div>
    </div>
    """)

    md("<div style='height:34px;'></div>")

    # =========================================================
    # COACH: SPUNTI PER OGNI FASE (non prescrizioni)
    # =========================================================
    section_head("Spunti pratici", "Prima, durante e dopo la corsa",
                 "Indicazioni generali da adattare a te. Cambiano in base all'opzione più vicina ai segnali, ma la scelta resta tua.")

    if liv == "basso":
        dinamica_pacing = "Se confermi, il tuo ritmo abituale va bene: usa la stima del passo come riferimento, non come obiettivo."
        dinamica_resp = "Respira in modo naturale; se ti aiuta, uno schema 3:3 in riscaldamento e 2:2 quando il ritmo sale."
        dinamica_rec = "Recupero come al solito: defaticamento, idratazione, eventualmente un massaggio leggero."
    elif liv == "medio":
        dinamica_pacing = "Se riconsideri, scegli tu la leva: ritmo più comodo, percorso più piatto o seduta più corta."
        dinamica_resp = "Allungare l'espirazione (schema 3:4) può aiutarti a restare in un ritmo controllato."
        dinamica_rec = "Cura idratazione e sali minerali; scegli il recupero che di solito ti fa stare meglio."
    else:
        dinamica_pacing = "Se rinvii, puoi sostituire la seduta con una camminata o mobilità leggera, oppure riposare del tutto."
        dinamica_resp = "Qualche minuto di respirazione lenta e profonda dal naso può aiutarti a scaricare la giornata."
        dinamica_rec = "Stretching passivo leggero o tecniche di rilassamento, se ti fanno bene."

    coach_content = {
        "1. Prima di correre": {
            "colore": C_SONNO,
            "blocchi": [
                ("Attivazione", [
                    "Cammina sui talloni e poi sulle punte (30 secondi ciascuno) per attivare caviglie e piede.",
                    "5 minuti di mobilità dinamica: slanci di gamba avanti/lato, rotazioni delle anche, affondi controllati.",
                    "Prima di correre preferisci la mobilità dinamica allo stretching statico prolungato.",
                ]),
                ("Mente e piano", [
                    f"Per partire puoi usare {zona_consigliata}: i primi 10 minuti devono sembrarti facili.",
                    "Qualche respiro profondo prima di avviare il cronometro aiuta a lasciare fuori la giornata.",
                    f"Spunto di oggi: {dinamica_pacing}",
                ]),
            ],
        },
        "2. Durante la corsa": {
            "colore": C_AMBRA,
            "blocchi": [
                ("Postura e ritmo", [
                    f"Cadenza: {cadenza_target}. Passi un po' più corti e frequenti tendono a ridurre l'impatto sulle ginocchia.",
                    "Busto leggermente inclinato in avanti dalle caviglie, sguardo avanti e non sui piedi.",
                    "Rilassa mani, spalle e mascella: la tensione si trasmette al resto del corpo.",
                ]),
                ("Sensazioni e sicurezza", [
                    f"Respirazione: {dinamica_resp}",
                    "Distingui la fatica normale dal dolore acuto o da una fitta: in quel caso fermati.",
                    "Dopo 15 minuti chiediti come stai rispetto a quanto previsto: puoi sempre rivedere la seduta strada facendo.",
                ]),
            ],
        },
        "3. Dopo la corsa": {
            "colore": C_RPE,
            "blocchi": [
                ("Rientro alla calma", [
                    "Non fermarti di colpo: cammina qualche minuto finché il respiro torna comodo.",
                    "Nelle ore successive reintegra carboidrati, proteine e liquidi.",
                    "Registra l'RPE reale della seduta: è un dato del dopo, serve a migliorare lo storico (non la stima di oggi).",
                ]),
                ("Cura dei muscoli", [
                    "Stretching passivo tenendo ogni posizione 30-60 secondi (polpacci, posteriori della coscia, flessori dell'anca).",
                    "Foam roller lento: se trovi un punto dolente, fermati lì e respira.",
                ]),
            ],
        },
        "4. Sera e sonno": {
            "colore": C_VIOLA,
            "blocchi": [
                ("Scaricare la giornata", [
                    "Recupero: " + dinamica_rec,
                    "Se oggi lo stress era alto, 10 minuti di rilassamento guidato prima di dormire possono aiutare.",
                ]),
                ("Dormire meglio", [
                    f"Obiettivo per stanotte: avvicinarti a {max(7.5, ore_s + 0.5):.1f} ore di sonno.",
                    "Riduci schermi e luce intensa nell'ultima ora prima di dormire.",
                ]),
            ],
        },
    }

    tabs = st.tabs(list(coach_content.keys()))
    for tab, (nome_tab, contenuto) in zip(tabs, coach_content.items()):
        with tab:
            blocchi_html = ""
            for label, bullets in contenuto["blocchi"]:
                bullets_html = "".join(f"<li>{b}</li>" for b in bullets)
                blocchi_html += (f"<div class='coach-block' style='--block-color: {contenuto['colore']};'>"
                                 f"<div class='label'>{label}</div><ul>{bullets_html}</ul></div>")
            md(f"<div class='panel' style='padding: 20px;'>{blocchi_html}</div>")

    md("<div style='height:34px;'></div>")

    # =========================================================
    # CORSIE DI FREQUENZA CARDIACA (relative al tuo storico)
    # =========================================================
    section_head("Riferimento", "Le tue corsie di frequenza cardiaca",
                 "Soglie relative alla tua FC media storica (± mezza deviazione standard), non zone fisiologiche da test.")

    corsie = [
        ("1", "Sotto la tua media", "Corsia bassa · base aerobica", "Sforzo facile: riesci a parlare senza fatica. Utile per accumulare chilometri senza aggiungere stanchezza.", C_RPE),
        ("2", "Intorno alla tua media", "Corsia media · ritmo sostenuto", "Respiro più profondo ma controllato: il ritmo tipico delle tue corse.", C_AMBRA),
        ("3", "Sopra la tua media", "Corsia alta · sforzo intenso", "Parlare diventa difficile. Da dosare, soprattutto nei giorni in cui i segnali si discostano dal tuo storico.", C_STRESS),
    ]

    pct_zone = [None, None, None]
    if 'FC Media' in df_adv.columns:
        df_90 = df_adv[df_adv['Data_Chart'] >= df_adv['Data_Chart'].max() - pd.Timedelta(days=90)]
        fc_serie = pd.to_numeric(df_90['FC Media'], errors='coerce').dropna()
        fc_tutte = pd.to_numeric(df_adv['FC Media'], errors='coerce').dropna()
        n_tot = len(fc_serie)
        if n_tot and len(fc_tutte):
            fc_media_glob = fc_tutte.mean()
            fc_std_glob = fc_tutte.std() if fc_tutte.std() > 0 else 1.0
            soglia_bassa = fc_media_glob - 0.5 * fc_std_glob
            soglia_alta = fc_media_glob + 0.5 * fc_std_glob
            pct_zone = [
                float((fc_serie < soglia_bassa).sum()) / n_tot * 100,
                float(((fc_serie >= soglia_bassa) & (fc_serie <= soglia_alta)).sum()) / n_tot * 100,
                float((fc_serie > soglia_alta).sum()) / n_tot * 100,
            ]

    zona_oggi_map = {"basso": 0, "medio": 0, "alto": None}
    indice_zona_oggi = zona_oggi_map.get(liv, 0)

    if pct_zone[0] is not None:
        gz1, gz2, gz3 = st.columns(3)
        for gcol_widget, (idx, corsia) in zip([gz1, gz2, gz3], enumerate(corsie)):
            num, zt, zn, zd, zcol = corsia
            gauge_zona_svg = disegna_gauge_circolare(pct_zone[idx], zcol, size=150, label=f"CORSIA {num}", mostra_percento=True)
            with gcol_widget:
                embed_svg(gauge_zona_svg, height=165, extra_padding=6)
                if idx == indice_zona_oggi:
                    md(f"<p class='mini-caption' style='text-align:center; color:{zcol}; margin-top:-10px;'><strong>Riferimento se esci oggi</strong></p>")
        md("""
        <p class='mini-caption' style='text-align:center; margin-top:2px;'>
            Percentuale di sedute, negli ultimi 90 giorni registrati, passate in ciascuna corsia.
        </p>
        """)
        md("<div style='height:14px;'></div>")

    cc1, cc2, cc3 = st.columns(3)
    for c, (num, zt, zn, zd, zcol) in zip([cc1, cc2, cc3], corsie):
        c.markdown(f"""
        <div class='zone-card' style='--zc:{zcol};'>
            <div class='zone-card-top'></div>
            <div class='zone-card-body'>
                <div class='zone-card-head'>
                    <div class='zone-badge'>{num}</div>
                    <div class='zone-head-txt'>
                        <span class='zone-eyebrow'>{zt}</span>
                        <span class='zone-title'>{zn}</span>
                    </div>
                </div>
                <p class='zone-desc'>{zd}</p>
            </div>
        </div>
        """, unsafe_allow_html=True)

    md("<div style='height:34px;'></div>")

    # =========================================================
    # MODULO ESPLORATIVO: COSA VEDONO I MODELLI
    # =========================================================
    section_head("Intelligenza Artificiale · modulo esplorativo", "Sotto il cofano: cosa vedono i modelli",
                 "Questi modelli descrivono il tuo storico e alimentano l'indice di attenzione. Non decidono per te e non producono la stima del passo.")

    modelli_spiegazione = [
        ("Random Forest", C_RPE,
         "Tanti alberi decisionali guardano il tuo storico da angolazioni diverse e il risultato è la media dei loro voti. Coglie relazioni non lineari, tipo 'poco sonno pesa di più se lo stress è già alto'."),
        ("Logistic Regression", C_SONNO,
         "Più semplice e trasparente: un peso fisso per ogni fattore, poi la somma. Meno flessibile della Random Forest, ma facile da leggere."),
        ("K-Means (Clustering)", C_VIOLA,
         "Raggruppa le sedute passate in 'famiglie' simili. Oggi guarda a quale famiglia assomiglia la seduta prevista e com'è andata storicamente quella famiglia."),
        ("Linear Regression", C_AMBRA,
         "Stima la frequenza cardiaca media da velocità, temperatura e distanza. È un uso descrittivo sullo storico: la FC è un dato del dopo e non entra nella stima pre-corsa."),
    ]
    mc1, mc2, mc3, mc4 = st.columns(4)
    for col_widget, (nome_m, colore_m, spieg_m) in zip([mc1, mc2, mc3, mc4], modelli_spiegazione):
        col_widget.markdown(f"""
        <div class='lane-chip' style='--zc:{colore_m}; min-height:200px;'>
            <div class='zt'>Modello</div>
            <div class='zn' style='color:{colore_m}; font-size:1.05em;'>{nome_m}</div>
            <div class='zd'>{spieg_m}</div>
        </div>
        """, unsafe_allow_html=True)

    md("<div style='height:24px;'></div>")

    componenti_oggi = {
        "Regole (sonno, stress, sforzo)": risk_score_euristico,
        "Random Forest": analisi_ml["componenti"]["random_forest"],
        "Logistic Regression": analisi_ml["componenti"]["logistic"],
        "Profilo storico (Cluster)": analisi_ml["componenti"]["cluster"],
        "Trend fisiologico (FC)": analisi_ml["componenti"]["trend_fisiologico"],
    }
    pesi_map = {
        "Regole (sonno, stress, sforzo)": PESI_RISCHIO["euristica"],
        "Random Forest": PESI_RISCHIO["random_forest"],
        "Logistic Regression": PESI_RISCHIO["logistic"],
        "Profilo storico (Cluster)": PESI_RISCHIO["cluster"],
        "Trend fisiologico (FC)": PESI_RISCHIO["trend_fisiologico"],
    }
    colori_comp = {
        "Regole (sonno, stress, sforzo)": TXT_TERTIARY, "Random Forest": C_RPE, "Logistic Regression": C_SONNO,
        "Profilo storico (Cluster)": C_VIOLA, "Trend fisiologico (FC)": C_AMBRA,
    }
    sigle_comp = {
        "Regole (sonno, stress, sforzo)": "RG", "Random Forest": "RF", "Logistic Regression": "LR",
        "Profilo storico (Cluster)": "KM", "Trend fisiologico (FC)": "LM",
    }

    # ---- Cosa segnalano i 5 indicatori (non è un voto sulla seduta) ----
    def livello_da_score(v):
        if v < 40:
            return ("BASSO", C_RPE)
        elif v < 70:
            return ("MEDIO", C_AMBRA)
        return ("ALTO", C_STRESS)

    verdetti = {k: livello_da_score(v) for k, v in componenti_oggi.items()}
    conteggio_verdetti = {}
    for _, (etichetta, _) in verdetti.items():
        conteggio_verdetti[etichetta] = conteggio_verdetti.get(etichetta, 0) + 1
    verdetto_maggioranza = max(conteggio_verdetti, key=conteggio_verdetti.get)
    n_maggioranza = conteggio_verdetti[verdetto_maggioranza]
    colore_maggioranza = {"BASSO": C_RPE, "MEDIO": C_AMBRA, "ALTO": C_STRESS}[verdetto_maggioranza]

    chips_html = "".join(
        "<div style='flex:1; min-width:140px; background:rgba(255,255,255,0.02); "
        f"border:1px solid {PANEL_BD}; border-radius:10px; padding:14px; text-align:center;'>"
        f"{model_glyph(verdetti[nome][1], sigle_comp[nome])}"
        f"<div style='font-family:Inter,sans-serif; font-size:.78em; color:{TXT_SECONDARY}; margin-bottom:8px;'>{nome}</div>"
        f"<div class='value-pill' style='color:{verdetti[nome][1]}; background:{verdetti[nome][1]}1A; "
        f"font-family:JetBrains Mono,monospace; font-size:.78em; font-weight:700;'>{verdetti[nome][0]}</div>"
        "</div>"
        for nome in componenti_oggi.keys()
    )
    md(f"""
    <div class='hero-panel' style='--hero-color:{colore_maggioranza}; padding:28px 34px;'>
        <p class='hero-kicker'>Cosa segnalano i 5 indicatori</p>
        <div style='display:flex; align-items:baseline; gap:14px; flex-wrap:wrap; margin-bottom:22px;'>
            <span style='font-family:Oswald,sans-serif; font-weight:700; font-size:2.1rem; text-transform:uppercase; color:{colore_maggioranza};'>{n_maggioranza}/5 segnalano un livello {verdetto_maggioranza}</span>
        </div>
        <div style='display:flex; gap:14px; flex-wrap:wrap;'>{chips_html}</div>
    </div>
    """)

    md("<div style='height:24px;'></div>")

    c_wow1, c_wow2 = st.columns([1.4, 1])
    with c_wow1:
        with pannello():
            md("<p class='eyebrow'>La forma dei segnali di oggi</p>")
            nomi_radar = list(componenti_oggi.keys())
            valori_radar = [componenti_oggi[k] for k in nomi_radar] + [componenti_oggi[nomi_radar[0]]]
            categorie_radar = nomi_radar + [nomi_radar[0]]
            fig_radar = go.Figure()
            fig_radar.add_trace(go.Scatterpolar(
                r=valori_radar, theta=categorie_radar, fill='toself',
                line=dict(color=col, width=2), fillcolor=f"{col}33",
                marker=dict(size=7, color=col),
            ))
            fig_radar.update_layout(
                polar=dict(
                    bgcolor=PANEL_BG,
                    radialaxis=dict(visible=True, range=[0, 100], gridcolor=PANEL_BD, linecolor=PANEL_BD, tickfont=dict(color=TXT_TERTIARY, size=9)),
                    angularaxis=dict(gridcolor=PANEL_BD, linecolor=PANEL_BD, tickfont=dict(color=TXT_SECONDARY, size=10)),
                ),
                paper_bgcolor=PANEL_BG, showlegend=False,
                margin=dict(l=70, r=70, t=20, b=20), height=320,
                font=dict(color=TXT_SECONDARY, family="Inter, sans-serif"),
            )
            mostra_grafico(fig_radar, config_pulita)
            md("<div class='chart-caption'>Più il poligono si allarga verso i bordi, più quel segnale si discosta dal tuo storico. Una forma piccola e compatta vicino al centro indica una giornata nella norma.</div>")
    with c_wow2:
        valori_componenti = list(componenti_oggi.values())
        std_componenti = float(np.std(valori_componenti))
        concordanza_pct = max(0, min(100, 100 - std_componenti * 1.8))
        gauge_concordanza_svg = disegna_gauge_circolare(concordanza_pct, col, size=210, label="CONCORDANZA %")
        with pannello():
            md("<p class='eyebrow'>Quanto sono d'accordo i segnali</p>")
            embed_svg(gauge_concordanza_svg, height=230, extra_padding=6)
            if concordanza_pct >= 75:
                conc_txt = "Alta concordanza: i 5 segnali raccontano più o meno la stessa storia."
            elif concordanza_pct >= 50:
                conc_txt = "Concordanza media: qualche segnale si discosta dagli altri. Leggi il dettaglio qui sotto prima di scegliere."
            else:
                conc_txt = "Bassa concordanza: i segnali non sono allineati oggi. Dai più peso alle tue sensazioni e al contesto."
            md(f"<div class='chart-caption'>{conc_txt}</div>")

    md("<div style='height:24px;'></div>")

    # ---- Breakdown dei contributi all'indice ----
    c_ml1, c_ml2 = st.columns(2)

    nomi_comp = list(componenti_oggi.keys())
    contributi_pesati = [componenti_oggi[k] * pesi_map[k] for k in nomi_comp]
    fig_contrib = go.Figure(go.Bar(
        y=nomi_comp, x=contributi_pesati, orientation='h',
        marker_color=[colori_comp[k] for k in nomi_comp],
        text=[f"{v:.1f} pt" for v in contributi_pesati], textposition='outside',
        textfont=dict(color=TXT_SECONDARY, size=10), cliponaxis=False,
    ))
    fig_contrib.update_layout(**layout_base)
    fig_contrib.update_layout(xaxis=dict(title="Punti sul totale (0-100)"), margin=dict(l=190, r=50, t=10, b=32))
    fattore_dominante = nomi_comp[contributi_pesati.index(max(contributi_pesati))]
    contrib_txt = f"L'indice di attenzione di oggi (<strong>{risk_score:.0f}%</strong>) è la somma pesata di questi 5 segnali. Quello che pesa di più oggi è: <strong>{fattore_dominante}</strong>."
    chart_card(c_ml1, "Da dove nasce l'indice di oggi", fig_contrib, contrib_txt, C_AMBRA)

    # ---- Feature importance Random Forest ----
    importanze = sorted(zip(FEATURE_LABELS_CLASS, class_bundle["rf_model"].feature_importances_), key=lambda t: t[1])
    fig_imp = go.Figure(go.Bar(
        y=[i[0] for i in importanze], x=[i[1] * 100 for i in importanze], orientation='h',
        marker_color=C_RPE, text=[f"{i[1] * 100:.0f}%" for i in importanze], textposition='outside',
        textfont=dict(color=TXT_SECONDARY, size=10), cliponaxis=False,
    ))
    fig_imp.update_layout(**layout_base)
    fig_imp.update_layout(xaxis=dict(title="Importanza relativa (%)"), margin=dict(l=110, r=50, t=10, b=32))
    imp_txt = f"Mostra quali fattori la Random Forest guarda di più nello storico. Oggi il segnale più determinante è: <strong>{fattore_ml}</strong>. Importanza non vuol dire causa."
    chart_card(c_ml2, "Cosa guarda di più la Random Forest", fig_imp, imp_txt, C_RPE)

    md("<div style='height:24px;'></div>")

    c_ml3, c_ml4 = st.columns(2)

    # ---- Coefficienti Logistic Regression ----
    coefs = sorted(zip(FEATURE_LABELS_CLASS, class_bundle["log_model"].coef_[0]), key=lambda t: t[1])
    fig_log = go.Figure(go.Bar(
        y=[c[0] for c in coefs], x=[c[1] for c in coefs], orientation='h',
        marker_color=[C_STRESS if c[1] > 0 else C_RPE for c in coefs],
        text=[f"{c[1]:+.2f}" for c in coefs], textposition='outside',
        textfont=dict(color=TXT_SECONDARY, size=10), cliponaxis=False,
    ))
    fig_log.add_vline(x=0, line_color=PANEL_BD_H, line_width=1)
    fig_log.update_layout(**layout_base)
    fig_log.update_layout(xaxis=dict(title="Coefficiente (verde = abbassa l'indice, rosso = lo alza)"), margin=dict(l=110, r=50, t=10, b=32))
    log_txt = "La Logistic Regression assegna un peso fisso a ogni fattore: barra rossa vuol dire che quel fattore, quando sale, alza l'indice; barra verde che lo abbassa. A differenza della Random Forest, la relazione è sempre lineare."
    chart_card(c_ml3, "Come pesa i fattori la Logistic Regression", fig_log, log_txt, C_SONNO)

    # ---- Cluster storico ----
    rischio_cluster_series = cluster_bundle["rischio_per_cluster"]
    cluster_oggi_id = analisi_ml["cluster_oggi"] - 1
    fig_clust = go.Figure(go.Bar(
        x=[f"Profilo {int(cid) + 1}" for cid in rischio_cluster_series.index], y=rischio_cluster_series.values,
        marker_color=[C_VIOLA if int(cid) == cluster_oggi_id else TXT_TERTIARY for cid in rischio_cluster_series.index],
        text=[f"{v:.0f}%" for v in rischio_cluster_series.values], textposition='outside',
        textfont=dict(color=TXT_SECONDARY, size=10), cliponaxis=False,
    ))
    fig_clust.update_layout(**layout_base)
    fig_clust.update_layout(yaxis=dict(title="% sedute segnalate (storico)"))
    rischio_cluster_oggi_pct = float(rischio_cluster_series.get(cluster_oggi_id, 0.0))
    sil = cluster_bundle.get('silhouette') if isinstance(cluster_bundle, dict) else None
    clust_txt = (f"Il K-Means ha raggruppato le sedute passate in {len(rischio_cluster_series)} profili. "
                 f"La seduta prevista per oggi assomiglia al <strong>Profilo {analisi_ml['cluster_oggi']}</strong> (in viola), "
                 f"in cui storicamente il <strong>{rischio_cluster_oggi_pct:.0f}%</strong> delle sedute è stato segnalato.")
    if sil is not None and sil < 0.25:
        clust_txt += f" Silhouette {sil:.2f}: i profili si sovrappongono parecchio, leggili come tendenze e non come categorie nette."
    chart_card(c_ml4, "In quale 'famiglia' di sedute rientra oggi", fig_clust, clust_txt, C_VIOLA)

    md("<div style='height:24px;'></div>")

    # ---- Storico onesto: indice RF su ogni giorno passato (cross_val_predict) ----
    df_rf_hist = _allinea(class_bundle["y_proba_rf"], df_base.copy())
    df_rf_hist['Rischio_RF_Storico'] = df_rf_hist['_v'] * 100
    if date_col:
        df_rf_hist['Data_Chart'] = pd.to_datetime(df_rf_hist[date_col], errors='coerce')
    else:
        df_rf_hist['Data_Chart'] = pd.date_range(end=pd.Timestamp.today(), periods=len(df_rf_hist))
    df_rf_hist = df_rf_hist.sort_values('Data_Chart').dropna(subset=['Data_Chart']).tail(60)

    fig_rf_hist = go.Figure()
    fig_rf_hist.add_hrect(y0=0, y1=25, fillcolor=f"{C_RPE}1A", line_width=0, layer="below")
    fig_rf_hist.add_hrect(y0=25, y1=60, fillcolor=f"{C_AMBRA}1A", line_width=0, layer="below")
    fig_rf_hist.add_hrect(y0=60, y1=100, fillcolor=f"{C_STRESS}1A", line_width=0, layer="below")
    fig_rf_hist.add_trace(go.Scatter(
        x=df_rf_hist['Data_Chart'], y=df_rf_hist['Rischio_RF_Storico'], mode='lines',
        line=dict(color=TXT_PRIMARY, width=2, shape='spline'), fill='tozeroy',
        fillcolor='rgba(248,249,250,0.06)',
    ))
    fig_rf_hist.add_hline(
        y=rischio_ml, line_dash="dash", line_color=col, line_width=2,
        annotation_text=f"Oggi: {rischio_ml:.0f}%", annotation_font_color=col,
        annotation_position="top left", annotation_font_size=12,
    )
    fig_rf_hist.update_layout(**layout_base)
    fig_rf_hist.update_layout(yaxis=dict(title="Indice RF (%)", range=[0, 100]))
    rf_hist_txt = f"La stima della Random Forest ricalcolata su ogni giorno del tuo storico con validazione incrociata (il modello non ha visto quel giorno in addestramento). La linea tratteggiata mostra dove ti trovi oggi ({rischio_ml:.0f}%) rispetto allo storico recente."
    chart_card(st.container(), "Come avrebbe letto la Random Forest ogni giorno passato", fig_rf_hist, rf_hist_txt, TXT_PRIMARY)

    # ---- Linear Regression: FC reale vs prevista (descrittivo) ----
    if 'FC Media' in df_base.columns:
        df_reg_chart = _allinea(reg_bundle["fc_predetta"], df_base.copy()).rename(columns={'_v': 'FC_Prevista'})
        if date_col:
            df_reg_chart['Data_Chart'] = pd.to_datetime(df_reg_chart[date_col], errors='coerce')
        else:
            df_reg_chart['Data_Chart'] = pd.date_range(end=pd.Timestamp.today(), periods=len(df_reg_chart))
        df_reg_chart = df_reg_chart.sort_values('Data_Chart').dropna(subset=['Data_Chart']).tail(60)

        fig_reg = go.Figure()
        fig_reg.add_trace(go.Scatter(
            x=df_reg_chart['Data_Chart'], y=df_reg_chart['FC Media'], mode='lines',
            line=dict(color=C_STRESS, width=2), name="FC reale",
        ))
        fig_reg.add_trace(go.Scatter(
            x=df_reg_chart['Data_Chart'], y=df_reg_chart['FC_Prevista'], mode='lines',
            line=dict(color=TXT_TERTIARY, width=2, dash='dot'), name="FC prevista",
        ))
        fig_reg.update_layout(**layout_base)
        fig_reg.update_layout(
            yaxis=dict(title="Battiti al minuto"), showlegend=True,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(size=10)),
        )
        residuo_oggi = analisi_ml["residuo_recente_bpm"]
        if residuo_oggi > 3:
            reg_txt = f"Nelle ultime sedute il cuore ha battuto in media <strong>{residuo_oggi:+.1f} bpm</strong> più di quanto ritmo e meteo farebbero prevedere. È un dato da rileggere con calma, non una diagnosi."
        elif residuo_oggi < -3:
            reg_txt = f"Nelle ultime sedute il cuore ha battuto in media <strong>{residuo_oggi:+.1f} bpm</strong> meno del previsto: a parità di ritmo e meteo, lo sforzo cardiaco è stato più basso."
        else:
            reg_txt = f"Nelle ultime sedute la differenza tra battito reale e previsto è stata di <strong>{residuo_oggi:+.1f} bpm</strong>, nella norma."
        reg_txt += " Uso descrittivo: la FC si misura durante la corsa e non entra nella stima pre-corsa."
        chart_card(st.container(), "FC reale vs FC prevista (Linear Regression)", fig_reg, reg_txt, C_AMBRA)

    # ---- Affidabilità dei modelli ----
    md("<div style='height:10px;'></div>")
    metr_rf = class_bundle["metriche"]["rf"]
    metr_log = class_bundle["metriche"]["log"]
    mae_passo_txt = (f"{stima['mae_modello']:.0f} s/km" if stima["mae_modello"] is not None else "N/D")
    md(f"""
    <div class='panel' style='padding:24px;'>
        <p class='eyebrow' style='margin-bottom:16px;'>Quanto ci si può fidare dei modelli</p>
        <div class='hud-grid'>
            <div class='hud-stat'>
                <h2 style='color:{TXT_PRIMARY};'>{mae_passo_txt}</h2>
                <div class='mini-caption' style='margin:4px 0 0 0;'>Errore medio stima passo<br>(test cronologico)</div>
            </div>
            <div class='hud-stat'>
                <h2 style='color:{C_RPE};'>{metr_rf['auc']:.2f}</h2>
                <div class='mini-caption' style='margin:4px 0 0 0;'>AUC Random Forest<br>(1.0 = perfetto, 0.5 = a caso)</div>
            </div>
            <div class='hud-stat'>
                <h2 style='color:{C_SONNO};'>{metr_log['auc']:.2f}</h2>
                <div class='mini-caption' style='margin:4px 0 0 0;'>AUC Logistic Regression</div>
            </div>
            <div class='hud-stat'>
                <h2 style='color:{C_AMBRA};'>{reg_bundle['r2']:.2f}</h2>
                <div class='mini-caption' style='margin:4px 0 0 0;'>R² Linear Regression FC</div>
            </div>
            <div class='hud-stat'>
                <h2 style='color:{C_VIOLA};'>{cluster_bundle['silhouette']:.2f}</h2>
                <div class='mini-caption' style='margin:4px 0 0 0;'>Silhouette K-Means<br>(quanto sono distinti i profili)</div>
            </div>
        </div>
        <div class='chart-caption' style='margin-top:16px;'>
            Questi numeri misurano i modelli sul tuo storico, non la giornata di oggi. Con pochi dati personali le metriche sono instabili:
            per questo la dashboard mette sempre la stima accanto al riferimento storico e lascia la decisione all'atleta.
        </div>
    </div>
    """)

    md("<div style='height:34px;'></div>")

    # =========================================================
    # SEZIONE 1: DINAMICHE AVANZATE E CARICO
    # =========================================================
    section_head("Analisi storica", "Come sta cambiando il tuo carico",
                 "Indicatori descrittivi sul tuo storico. Il rapporto carico acuto/cronico (ACWR) qui è un proxy su RPE: la sua capacità di prevedere infortuni è discussa in letteratura.")

    c_adv1, c_adv2, c_adv3 = st.columns(3)

    # 1. MATRICE SONNO / STRESS
    if COL_SONNO and COL_STRESS:
        fig_matrix = go.Figure()
        fig_matrix.add_trace(go.Scatter(
            x=df_adv[COL_SONNO], y=df_adv[COL_STRESS], mode='markers',
            marker=dict(color=TXT_TERTIARY, size=6, opacity=0.4), hoverinfo='skip',
        ))
        fig_matrix.add_trace(go.Scatter(
            x=[ore_s], y=[stress_oggi], mode='markers+text',
            marker=dict(color=col, size=15, symbol='diamond', line=dict(width=2, color=TXT_PRIMARY)),
            text=["OGGI"], textposition="top center",
            textfont=dict(color=TXT_PRIMARY, size=11, family="JetBrains Mono, monospace"),
            name="Oggi",
        ))
        fig_matrix.add_hline(y=media_stress_90, line_dash="dot", line_color=PANEL_BD_H, opacity=0.7)
        fig_matrix.add_vline(x=media_sonno_90, line_dash="dot", line_color=PANEL_BD_H, opacity=0.7)
        fig_matrix.update_layout(**layout_base)
        fig_matrix.update_layout(xaxis=dict(title="Ore di sonno", range=[4, 10]), yaxis=dict(title="Stress lavoro", range=[0, 10.5]))

        if ore_s >= media_sonno_90 and stress_oggi <= media_stress_90:
            quad_txt = badge(C_RPE, "<strong>Sopra la media di sonno, sotto la media di stress:</strong> la giornata è tra le tue più favorevoli.")
        elif ore_s >= media_sonno_90 and stress_oggi > media_stress_90:
            quad_txt = badge(C_AMBRA, "<strong>Hai dormito come al solito, ma lo stress è sopra la tua media.</strong> Un elemento da pesare nella scelta di oggi.")
        elif ore_s < media_sonno_90 and stress_oggi <= media_stress_90:
            quad_txt = badge(C_ARANCIO, "<strong>Stress nella norma, sonno sotto la tua media.</strong> Tienine conto se la seduta prevista è impegnativa.")
        else:
            quad_txt = badge(C_STRESS, "<strong>Meno sonno e più stress del solito insieme.</strong> È la combinazione in cui RICONSIDERA o RINVIA meritano più attenzione.")
        chart_card(c_adv1, "Sonno vs stress: dove sei oggi", fig_matrix, quad_txt, col)
    else:
        c_adv1.warning("Colonne di sonno o stress non trovate.")

    # 2. ACUTE TO CHRONIC WORKLOAD RATIO (proxy su RPE, descrittivo)
    if 'RPE' in df_adv.columns:
        df_adv['RPE_7'] = df_adv['RPE'].rolling(7, min_periods=1).mean()
        df_adv['RPE_28'] = df_adv['RPE'].rolling(28, min_periods=1).mean()
        df_adv['ACWR'] = df_adv['RPE_7'] / df_adv['RPE_28'].replace(0, 0.1)

        fig_acwr = go.Figure()
        fig_acwr.add_hrect(y0=0.8, y1=1.3, fillcolor="rgba(48,209,88,0.1)", opacity=1, layer="below", line_width=0)
        fig_acwr.add_trace(go.Scatter(
            x=df_adv['Data_Chart'].tail(60), y=df_adv['ACWR'].tail(60), mode='lines',
            line=dict(color=C_AMBRA, width=2, shape='spline'),
        ))
        fig_acwr.add_hline(y=1.3, line_dash="dash", line_color=C_STRESS, line_width=1)

        serie_acwr = df_adv['ACWR'].dropna()
        acwr_attuale = float(serie_acwr.iloc[-1]) if not serie_acwr.empty else 1.0
        ultima_data = df_adv['Data_Chart'].iloc[-1] if not df_adv.empty else None
        if ultima_data is not None:
            fig_acwr.add_trace(go.Scatter(
                x=[ultima_data], y=[acwr_attuale], mode='markers+text',
                marker=dict(color=TXT_PRIMARY, size=10, line=dict(width=2, color=C_AMBRA)),
                text=[f"{acwr_attuale:.2f}"], textposition="top center",
                textfont=dict(color=TXT_PRIMARY, size=11, family="JetBrains Mono, monospace"),
                hoverinfo='skip',
            ))
        fig_acwr.update_layout(**layout_base)
        fig_acwr.update_layout(yaxis=dict(title="Rapporto 7 gg / 28 gg", range=[0.5, 2.0]))

        if acwr_attuale > 1.3:
            acwr_txt = badge(C_STRESS, "Sopra la fascia verde: <strong>lo sforzo percepito recente è salito più in fretta</strong> rispetto al mese. Un'informazione utile per scegliere tra le tre opzioni.")
        elif acwr_attuale < 0.8:
            acwr_txt = badge(C_SONNO, "Sotto la fascia verde: nelle ultime sedute lo sforzo percepito è stato più basso del tuo solito.")
        else:
            acwr_txt = badge(C_RPE, "Dentro la fascia verde: lo sforzo percepito recente è in linea con quello del mese.")
        chart_card(c_adv2, "Carico recente vs mese (proxy ACWR)", fig_acwr, acwr_txt, C_AMBRA)
    else:
        c_adv2.warning("Dati di sforzo percepito insufficienti per questo grafico.")

    # 3. PATTERN SETTIMANALE DELLO STRESS
    if COL_STRESS:
        df_adv['Giorno'] = df_adv['Data_Chart'].dt.dayofweek
        giorni_map = {0: 'Lun', 1: 'Mar', 2: 'Mer', 3: 'Gio', 4: 'Ven', 5: 'Sab', 6: 'Dom'}
        stress_giornaliero = df_adv.groupby('Giorno')[COL_STRESS].mean().reset_index()
        stress_giornaliero['Nome_Giorno'] = stress_giornaliero['Giorno'].map(giorni_map)

        if not stress_giornaliero.empty:
            fig_week = go.Figure(go.Bar(
                x=stress_giornaliero['Nome_Giorno'], y=stress_giornaliero[COL_STRESS],
                marker_color=TXT_TERTIARY, text=stress_giornaliero[COL_STRESS].round(1),
                textposition='outside', textfont=dict(color=TXT_SECONDARY, size=10), cliponaxis=False,
            ))
            giorno_max = stress_giornaliero.loc[stress_giornaliero[COL_STRESS].idxmax()]
            fig_week.add_trace(go.Bar(
                x=[giorno_max['Nome_Giorno']], y=[giorno_max[COL_STRESS]],
                marker_color=C_STRESS, text=[round(float(giorno_max[COL_STRESS]), 1)],
                textposition='outside', textfont=dict(color=C_STRESS, size=10), cliponaxis=False,
            ))
            fig_week.update_layout(**layout_base)
            fig_week.update_layout(yaxis=dict(range=[0, 10.5]), xaxis=dict(title="Giorno della settimana"), barmode='overlay')
            adv_week = f"Nel tuo storico il <strong>{giorno_max['Nome_Giorno']}</strong> è il giorno con lo stress medio più alto. Può essere utile tenerne conto quando pianifichi le sedute più impegnative."
            chart_card(c_adv3, "Stress medio per giorno", fig_week, adv_week, C_STRESS)
        else:
            c_adv3.warning("Dati storici insufficienti.")
    else:
        c_adv3.warning("Colonna Stress Lavoro non trovata.")

    md("<div style='height:34px;'></div>")

    # =========================================================
    # SEZIONE 2: TREND STORICI
    # =========================================================
    section_head("Trend storici", "Come cambiano le tue abitudini", "Gli ultimi 90 valori di sonno, stress e sforzo percepito, con l'ultimo valore evidenziato.")

    df_plot = df_adv.tail(90)

    def calcola_trend(serie):
        serie = pd.to_numeric(serie, errors='coerce').dropna()
        if len(serie) < 15:
            return 0
        return serie.tail(14).mean() - serie.head(len(serie) - 14).mean()

    def aggiungi_punto_finale(fig, df_sorgente, colonna, colore):
        validi = df_sorgente.dropna(subset=[colonna])
        if validi.empty:
            return
        ultimo = validi.iloc[-1]
        fig.add_trace(go.Scatter(
            x=[ultimo['Data_Chart']], y=[ultimo[colonna]], mode='markers+text',
            marker=dict(color=TXT_PRIMARY, size=9, line=dict(width=2, color=colore)),
            text=[f"{ultimo[colonna]:.1f}"], textposition="top center",
            textfont=dict(color=TXT_PRIMARY, size=11, family="JetBrains Mono, monospace"),
            hoverinfo='skip',
        ))

    r1c1, r1c2, r1c3 = st.columns(3)

    if COL_SONNO:
        trend_sonno = calcola_trend(df_plot[COL_SONNO])
        fig_t1 = go.Figure(go.Scatter(
            x=df_plot['Data_Chart'], y=df_plot[COL_SONNO], mode='lines',
            line=dict(color=C_SONNO, width=2), fill='tozeroy', fillcolor='rgba(46,144,255,0.08)',
        ))
        aggiungi_punto_finale(fig_t1, df_plot, COL_SONNO, C_SONNO)
        fig_t1.update_layout(**layout_base)
        fig_t1.update_layout(yaxis=dict(title="Ore a notte"))
        spieg_sonno = (badge(C_AMBRA, "Nelle ultime due settimane dormi meno della media del periodo. Andare a letto un po' prima può aiutare il recupero.")
                       if trend_sonno < -0.3 else
                       badge(C_RPE, "Le ore di sonno delle ultime due settimane sono in linea con il periodo."))
        chart_card(r1c1, "Andamento del sonno", fig_t1, spieg_sonno, C_SONNO)

    if COL_STRESS:
        trend_stress = calcola_trend(df_plot[COL_STRESS])
        fig_t2 = go.Figure(go.Scatter(
            x=df_plot['Data_Chart'], y=df_plot[COL_STRESS], mode='lines',
            line=dict(color=C_STRESS, width=2), fill='tozeroy', fillcolor='rgba(255,69,58,0.08)',
        ))
        aggiungi_punto_finale(fig_t2, df_plot, COL_STRESS, C_STRESS)
        fig_t2.update_layout(**layout_base)
        fig_t2.update_layout(yaxis=dict(title="Stress (0-10)", range=[0, 10.5]))
        spieg_stress = (badge(C_AMBRA, "Nelle ultime due settimane lo stress è sopra la media del periodo: un elemento in più da considerare quando scegli tra le tre opzioni.")
                        if trend_stress > 0.5 else
                        badge(C_RPE, "Lo stress delle ultime due settimane è in linea con il periodo."))
        chart_card(r1c2, "Andamento dello stress", fig_t2, spieg_stress, C_STRESS)

    if 'RPE' in df_plot.columns:
        trend_rpe = calcola_trend(df_plot['RPE'])
        fig_t3 = go.Figure(go.Scatter(
            x=df_plot['Data_Chart'], y=df_plot['RPE'], mode='lines',
            line=dict(color=C_RPE, width=2), fill='tozeroy', fillcolor='rgba(48,209,88,0.08)',
        ))
        aggiungi_punto_finale(fig_t3, df_plot, 'RPE', C_RPE)
        fig_t3.update_layout(**layout_base)
        fig_t3.update_layout(yaxis=dict(title="Sforzo percepito (0-10)", range=[0, 10.5]))
        spieg_rpe = (badge(C_AMBRA, "Nelle ultime due settimane le sedute ti sono sembrate più dure del solito: un dato da tenere presente nella scelta.")
                     if trend_rpe > 0.5 else
                     badge(C_RPE, "Lo sforzo percepito dopo le sedute è stabile."))
        chart_card(r1c3, "Andamento dello sforzo percepito (RPE)", fig_t3, spieg_rpe, C_RPE)

    md("<div style='height:34px;'></div>")

    # =========================================================
    # EXPORT REPORT
    # =========================================================
    section_head("Export", "Porta il report dal tuo coach", "Scarica l'analisi completa in formato testo o come pagina HTML con grafici e design.")

    coach_txt = ""
    for nome_tab, contenuto in coach_content.items():
        coach_txt += f"\n[{nome_tab.upper()}]\n"
        for label, bullets in contenuto["blocchi"]:
            coach_txt += f"  {label}:\n"
            for b in bullets:
                coach_txt += f"    - {b}\n"

    def _plain(html_txt):
        senza_tag = re.sub(r'<[^>]+>', '', html_txt)
        return senza_tag.replace('&nbsp;', ' ').strip()

    grafici_txt = "\n".join(f"  - {t}: {_plain(s)}" for t, s in insights_export)
    opzioni_txt = "\n".join(f"  - {k}{' (più vicina ai segnali)' if k == tit else ''}: {v['desc']}" for k, v in OPZIONI.items())

    report_testo = f"""--- RUNAI · REPORT PRE-CORSA ---
{PROTO_TXT}

Opzione più vicina ai segnali: {tit} (la decisione resta all'atleta)
Passo stimato oggi: {fmt_passo(stima['stima_s'])} /km · Riferimento storico: {fmt_passo(stima['rif_storico_s'])} /km
Distanza pianificata: {distanza_target:g} km
Carico ultimi 7 giorni: {fmt_num(carico_oggi)} km
Indice di attenzione: {risk_score:.0f}%
Indice sonno: {recovery_score:.0f}%
Carico mentale (SMA): {sma:.1f}

SINTESI: {_plain(hero_msg)}
{_plain(nota_coerenza)}

LE TRE OPZIONI:
{opzioni_txt}

NOTE SUI GRAFICI:
{grafici_txt}

SPUNTI PRATICI{coach_txt}
--------------------------------"""

    colb1, colb2 = st.columns(2)
    with colb1:
        bottone_download(label="Scarica TXT", data=report_testo, file_name="runai_report.txt", mime="text/plain")

    with colb2:
        charts_html = ""
        for i, (fig, (titolo_c, spiegazione_c)) in enumerate(zip(figs_per_export, insights_export)):
            include_js = 'inline' if i == 0 else False
            grafico_html = fig.to_html(full_html=False, include_plotlyjs=include_js, config={'displayModeBar': False})
            charts_html += f"""
            <div class='chart-block'>
                <p class='chart-block-title'>{titolo_c}</p>
                {grafico_html}
                <div class='chart-block-caption'><strong>Cosa significa questo grafico?</strong><br>{spiegazione_c}</div>
            </div>
            """

        coach_html = ""
        for nome_tab, contenuto in coach_content.items():
            blocchi_html = ""
            for label, bullets in contenuto["blocchi"]:
                bullets_html = "".join(f"<li>{b}</li>" for b in bullets)
                blocchi_html += f"<div class='coach-block' style='--block-color:{contenuto['colore']};'><div class='label'>{label}</div><ul>{bullets_html}</ul></div>"
            coach_html += f"<div class='panel' style='margin-bottom:14px;'><h3 style='margin-bottom:14px;'>{nome_tab}</h3>{blocchi_html}</div>"

        verdetti_html = "".join(
            f"<div class='verdict-chip'><div class='vc-name'>{nome}</div>"
            f"<div class='vc-badge' style='color:{verdetti[nome][1]}; background:{verdetti[nome][1]}1A;'>{verdetti[nome][0]}</div></div>"
            for nome in componenti_oggi.keys()
        )
        opzioni_html = "".join(
            f"<div class='verdict-chip' style='border-color:{v['colore'] if k == tit else PANEL_BD};'>"
            f"<div class='vc-badge' style='color:{v['colore']}; background:{v['colore']}1A;'>{k}</div>"
            f"<div class='vc-name' style='margin-top:8px;'>{v['desc']}</div></div>"
            for k, v in OPZIONI.items()
        )

        report_html_completo = f"""<!DOCTYPE html>
<html lang="it">
<head>
<meta charset="UTF-8">
<title>RunAI · Report pre-corsa — {tit}</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=Oswald:wght@500;600;700&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600;700&display=swap');
  * {{ box-sizing: border-box; }}
  body {{ background:#0A0E15; color:{TXT_SECONDARY}; font-family: Inter, sans-serif; padding: 36px; max-width:1100px; margin:0 auto; line-height:1.6; }}
  h1 {{ color:{col}; font-family:'Oswald',sans-serif; font-weight:600; text-transform:uppercase; font-size:1.7em; margin-bottom:4px; }}
  h2 {{ color:{TXT_PRIMARY}; font-family:'Oswald',sans-serif; font-weight:600; text-transform:uppercase; font-size:1.15em; margin:34px 0 14px 0; border-bottom:1px solid {PANEL_BD}; padding-bottom:10px; }}
  h3 {{ color:{TXT_PRIMARY}; font-family:'Oswald',sans-serif; font-weight:600; text-transform:uppercase; font-size:1em; }}
  p {{ margin: 0 0 10px 0; }}
  .eyebrow {{ font-family:'JetBrains Mono',monospace; font-size:.7em; letter-spacing:.14em; text-transform:uppercase; color:{TXT_TERTIARY}; margin:0 0 8px 0; font-weight:600; }}
  .proto {{ border:1px dashed {C_AMBRA}; background:rgba(255,159,10,0.06); border-radius:10px; padding:10px 14px; font-size:.85em; margin-bottom:18px; }}
  .proto strong {{ color:{C_AMBRA}; }}
  .hero-msg {{ font-size:1.02em; color:{TXT_SECONDARY}; max-width:720px; margin-bottom:8px; }}
  .coerenza-note {{ font-size:.85em; color:{TXT_TERTIARY}; margin-bottom:20px; }}
  .panel {{ background:{PANEL_BG}; border:1px solid {PANEL_BD}; border-radius:14px; padding:20px 22px; margin-bottom:14px; }}
  .hero-row {{ display:flex; align-items:center; gap:28px; flex-wrap:wrap; margin: 14px 0 6px 0; }}
  .hero-row .hero-gauge {{ flex-shrink:0; max-width:260px; }}
  .hero-row .hero-gauge svg {{ width:100%; height:auto; display:block; }}
  .hero-row .hero-telemetry {{ flex:1 1 380px; min-width:280px; }}
  .hero-row .hero-telemetry svg {{ width:100%; height:auto; display:block; }}
  .kpi-row {{ display:flex; gap:14px; flex-wrap:wrap; margin-top:18px; }}
  .kpi-row .panel {{ flex:1 1 22%; min-width:200px; }}
  .kpi-row .val {{ font-family:'JetBrains Mono',monospace; font-size:1.7em; color:{TXT_PRIMARY}; font-weight:600; }}
  .coach-block {{ margin-bottom:14px; border-left:3px solid var(--block-color); padding-left:14px; }}
  .coach-block .label {{ font-family:'Oswald',sans-serif; font-size:.85em; letter-spacing:.05em; text-transform:uppercase; margin-bottom:8px; font-weight:600; color:var(--block-color); }}
  .coach-block ul {{ margin:0; padding-left:18px; }}
  .coach-block li {{ margin-bottom:6px; font-size:.92em; }}
  .verdict-row {{ display:flex; gap:12px; flex-wrap:wrap; margin-bottom:20px; }}
  .verdict-chip {{ flex:1; min-width:130px; background:{PANEL_BG}; border:1px solid {PANEL_BD}; border-radius:10px; padding:12px; text-align:center; }}
  .verdict-chip .vc-name {{ font-size:.72em; color:{TXT_SECONDARY}; margin-bottom:8px; }}
  .verdict-chip .vc-badge {{ display:inline-block; font-family:'JetBrains Mono',monospace; font-weight:700; font-size:.78em; padding:4px 10px; border-radius:6px; }}
  .charts-grid {{ display:flex; flex-wrap:wrap; gap:18px; }}
  .chart-block {{ flex: 1 1 44%; min-width:320px; background:{PANEL_BG}; border:1px solid {PANEL_BD}; border-radius:12px; padding:14px; }}
  .chart-block-title {{ font-family:'Oswald',sans-serif; font-weight:600; text-transform:uppercase; letter-spacing:.02em; color:{TXT_PRIMARY}; font-size:.95em; margin-bottom:6px; }}
  .chart-block-caption {{ border-top:1px solid {PANEL_BD}; margin-top:10px; padding-top:10px; font-size:.85em; color:{TXT_SECONDARY}; }}
  .status-badge {{ display:inline-flex; align-items:center; }}
  .status-dot {{ display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:8px; vertical-align:middle; }}
  footer {{ margin-top:40px; padding-top:16px; border-top:1px solid {PANEL_BD}; font-size:.75em; color:{TXT_TERTIARY}; }}
</style>
</head>
<body>
  <p class="eyebrow">RunAI · Report pre-corsa — Generato il {pd.Timestamp.today().strftime('%d/%m/%Y')}</p>
  <div class="proto"><strong>PROTOTIPO</strong> · {PROTO_TXT}</div>
  <p class="eyebrow">I segnali di oggi sono più vicini a</p>
  <h1>{tit}</h1>
  <p class="hero-msg">{hero_msg}</p>
  <p class="coerenza-note">Indice dal modulo ML esplorativo: {rischio_ml:.0f}% · dalle regole: {risk_score_euristico:.0f}% · {nota_coerenza}</p>
  <div class="hero-row">
    <div class="hero-gauge">{gauge_svg}</div>
    <div class="hero-telemetry">{radar_svg}</div>
  </div>
  <div class="kpi-row">
    <div class="panel"><p class="eyebrow">Passo stimato oggi</p><div class="val">{fmt_passo(stima['stima_s'])} /km</div><p style="font-size:.8em; margin-top:6px;">Riferimento storico: {fmt_passo(stima['rif_storico_s'])} /km</p></div>
    <div class="panel"><p class="eyebrow">Distanza pianificata</p><div class="val">{distanza_target:g} km</div><p style="font-size:.8em; margin-top:6px;">Scelta dall'atleta</p></div>
    <div class="panel"><p class="eyebrow">Carico 7 giorni</p><div class="val">{fmt_num(carico_oggi)} km</div><p style="font-size:.8em; margin-top:6px;">Media storica: {fmt_num(media_carico_7)} km</p></div>
    <div class="panel"><p class="eyebrow">Indice di attenzione</p><div class="val" style="color:{col};">{risk_score:.0f}%</div><p style="font-size:.8em; margin-top:6px;">Non è una probabilità di infortunio</p></div>
  </div>

  <h2>Le tre opzioni</h2>
  <div class="verdict-row">{opzioni_html}</div>

  <h2>Cosa segnalano i 5 indicatori</h2>
  <p>{n_maggioranza} indicatori su 5 segnalano un livello <strong style="color:{colore_maggioranza};">{verdetto_maggioranza}</strong>.</p>
  <div class="verdict-row">{verdetti_html}</div>

  <h2>Spunti pratici</h2>{coach_html}
  <h2>Grafici analitici</h2>
  <p style="font-size:.88em;">Ogni grafico è accompagnato dalla spiegazione mostrata nella dashboard.</p>
  <div class="charts-grid">{charts_html}</div>
  <footer>Report generato da RunAI, prototipo non validato sul campo. Le stime si basano sui dati inseriti e sullo storico personale; la decisione sulla seduta resta all'atleta.</footer>
</body>
</html>"""

        bottone_download(label="Scarica HTML (grafici e design)", data=report_html_completo,
                         file_name="runai_report_completo.html", mime="text/html")
