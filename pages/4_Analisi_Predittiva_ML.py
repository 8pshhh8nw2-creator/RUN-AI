import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from utils.style import carica_css
from utils.data import carica_dati
from utils.components import header_block, get_svg_url, style_fig, SVG_ML
from utils.sidebar import sidebar_comune
from utils import ml_tesi as M

# =========================================================
# CONFIGURAZIONE
# =========================================================
st.set_page_config(page_title="Analisi predittiva", layout="wide")
carica_css()

if 'dati' not in st.session_state or st.session_state.dati is None:
    st.session_state.dati = carica_dati()
for k, v in (('device_connected', False), ('diario_note', []), ('analisi_fatta', False), ('risultati_analisi', {})):
    if k not in st.session_state:
        st.session_state[k] = v

# I filtri della sidebar non si applicano: la verifica usa sempre l'intero dataset in ordine di tempo.
sidebar_comune()

# Palette (coerente con le illustrazioni, tema "ice")
BG, BG2, BD = "#0B1017", "#0E1420", "#1E2836"
INK, SEC, TER = "#F2F5F9", "#B8C2D0", "#7F8A9B"
CYAN, BLUE, GREY, AMBER, ORANGE, GREEN = "#00E5FF", "#5B8CFF", "#6B7686", "#FFB020", "#FF6A3D", "#2EE6A6"
GRID = "rgba(255,255,255,0.06)"
MONO = "JetBrains Mono, Consolas, monospace"
COL = {"Banale": GREY, "Base": BLUE, "Contestuale": CYAN}


def rgba(hexc, a):
    h = hexc.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


# =========================================================
# STILE
# =========================================================
st.markdown(f"""
<style>
@keyframes rv {{ from {{ opacity:0; transform:translateY(10px); }} to {{ opacity:1; transform:none; }} }}
.px-hero {{ position:relative; overflow:hidden; background: radial-gradient(1200px 300px at 85% -20%, {rgba(CYAN, .10)} 0%, transparent 60%),
           linear-gradient(135deg, {BG2} 0%, #0F1828 100%); border:1px solid {BD}; border-radius:18px; padding:28px 32px; margin:4px 0 18px 0; animation: rv .5s ease-out; }}
.px-eyebrow {{ font-family:{MONO}; font-size:.70rem; letter-spacing:.16em; text-transform:uppercase; color:{CYAN}; font-weight:700; margin:0 0 10px 0; }}
.px-title {{ font-family:Inter,sans-serif; font-weight:700; font-size:1.55rem; color:{INK}; margin:0 0 8px 0; line-height:1.25; }}
.px-lead {{ font-family:Inter,sans-serif; color:{SEC}; font-size:.98rem; line-height:1.65; margin:0 0 20px 0; max-width:980px; }}
.px-lead strong {{ color:{INK}; }}
.px-grid {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap:12px; }}
.px-kpi {{ background: rgba(255,255,255,0.025); border:1px solid {BD}; border-radius:12px; padding:14px 16px; animation: rv .6s ease-out both; }}
.px-kpi .k {{ font-family:{MONO}; font-size:.66rem; letter-spacing:.14em; text-transform:uppercase; color:{TER}; }}
.px-kpi .v {{ font-family:{MONO}; font-weight:700; font-size:1.6rem; color:var(--c,{INK}); margin:6px 0 2px 0; }}
.px-kpi .v small {{ font-size:.85rem; color:{TER}; font-weight:500; }}
.px-kpi .d {{ font-family:Inter,sans-serif; font-size:.80rem; color:{SEC}; line-height:1.45; }}
.px-kpi .bar {{ height:3px; border-radius:2px; background:var(--c,{BD}); margin-top:10px; width:var(--w,100%); }}
.px-verdict {{ display:flex; gap:14px; align-items:flex-start; border:1px solid var(--c); background:{rgba(AMBER, .06)}; border-radius:12px; padding:14px 18px; margin:18px 0 0 0; }}
.px-verdict .tag {{ font-family:{MONO}; font-size:.68rem; font-weight:700; letter-spacing:.12em; padding:4px 10px; border-radius:6px; background:var(--c); color:{BG}; white-space:nowrap; }}
.px-verdict .tx {{ font-family:Inter,sans-serif; font-size:.93rem; color:{SEC}; line-height:1.6; }}
.px-verdict .tx strong {{ color:{INK}; }}
.px-sec {{ display:flex; align-items:center; gap:14px; margin:30px 0 6px 0; }}
.px-sec .n {{ font-family:{MONO}; font-size:.72rem; color:{CYAN}; font-weight:700; letter-spacing:.12em; }}
.px-sec h3 {{ margin:0; font-family:Inter,sans-serif; font-weight:700; color:{INK}; font-size:1.12rem; }}
.px-sec .rule {{ flex:1; height:1px; background:linear-gradient(90deg, {BD}, transparent); }}
.px-sub {{ font-family:Inter,sans-serif; color:{TER}; font-size:.88rem; margin:0 0 10px 0; }}
.px-explain {{ display:grid; grid-template-columns: 1fr 1fr; gap:12px; margin:2px 0 8px 0; }}
.px-explain > div {{ background:rgba(255,255,255,0.02); border:1px solid {BD}; border-radius:10px; padding:12px 14px; }}
.px-explain .h {{ font-family:{MONO}; font-size:.64rem; letter-spacing:.14em; text-transform:uppercase; color:{TER}; margin-bottom:6px; }}
.px-explain .h.dice {{ color:{CYAN}; }}
.px-explain p {{ margin:0; font-family:Inter,sans-serif; font-size:.88rem; color:{SEC}; line-height:1.6; }}
.px-explain p strong {{ color:{INK}; }}
@media (max-width: 900px) {{ .px-explain {{ grid-template-columns: 1fr; }} }}
.px-steps {{ display:grid; grid-template-columns: repeat(5, 1fr); gap:10px; margin:8px 0 4px 0; }}
.px-step {{ border:1px solid {BD}; border-radius:10px; padding:12px 14px; background:rgba(255,255,255,0.02); position:relative; }}
.px-step .i {{ font-family:{MONO}; color:{CYAN}; font-size:.72rem; font-weight:700; }}
.px-step .t {{ font-family:Inter,sans-serif; color:{INK}; font-weight:600; font-size:.92rem; margin:4px 0; }}
.px-step .d {{ font-family:Inter,sans-serif; color:{SEC}; font-size:.80rem; line-height:1.45; }}
@media (max-width: 1100px) {{ .px-steps {{ grid-template-columns: 1fr 1fr; }} }}
.px-list {{ font-family:Inter,sans-serif; color:{SEC}; font-size:.93rem; line-height:1.7; margin:4px 0 0 0; padding-left:18px; }}
.px-list strong {{ color:{INK}; }}
.px-box {{ background:rgba(255,255,255,0.025); border:1px solid {BD}; border-top:2px solid var(--c,{BD}); border-radius:10px; padding:12px 14px; text-align:center; }}
.px-box .n {{ font-family:{MONO}; font-size:1.6rem; font-weight:700; color:var(--c,{INK}); }}
.px-box .t {{ font-family:Inter,sans-serif; font-size:.80rem; color:{SEC}; line-height:1.4; margin-top:2px; }}
.px-warn {{ border-left:3px solid {AMBER}; background:{rgba(AMBER, .05)}; padding:10px 14px; border-radius:0 8px 8px 0; font-family:Inter,sans-serif; font-size:.88rem; color:{SEC}; margin:8px 0; }}
.px-warn strong {{ color:{INK}; }}
</style>
""", unsafe_allow_html=True)


def sezione(num, titolo, sotto=""):
    st.markdown(f"<div class='px-sec'><span class='n'>{num}</span><h3>{titolo}</h3><div class='rule'></div></div>"
                + (f"<p class='px-sub'>{sotto}</p>" if sotto else ""), unsafe_allow_html=True)


def spiega(come, dice):
    st.markdown(f"<div class='px-explain'><div><div class='h'>Come leggerlo</div><p>{come}</p></div>"
                f"<div><div class='h dice'>Cosa dice</div><p>{dice}</p></div></div>", unsafe_allow_html=True)


def kpi(k, v, d, c=INK, w=100, unit=""):
    u = f" <small>{unit}</small>" if unit else ""
    return (f"<div class='px-kpi' style='--c:{c}; --w:{w:.0f}%;'><div class='k'>{k}</div><div class='v'>{v}{u}</div>"
            f"<div class='d'>{d}</div><div class='bar'></div></div>")


def box(n, t, c=INK):
    return f"<div class='px-box' style='--c:{c};'><div class='n'>{n}</div><div class='t'>{t}</div></div>"


def warn(html):
    st.markdown(f"<div class='px-warn'>{html}</div>", unsafe_allow_html=True)


def lay(fig, h=360, titolo="", sotto="", legenda=True):
    t = f"<b>{titolo}</b>" + (f"<br><span style='font-size:12px;color:{TER}'>{sotto}</span>" if sotto else "")
    fig.update_layout(
        height=h, title=dict(text=t, x=0, xanchor="left", y=0.97, yanchor="top"),
        hoverlabel=dict(bgcolor=BG2, bordercolor=BD, font=dict(family="Inter", color=INK)),
        legend=dict(orientation="h", y=1.0, yanchor="bottom", x=1, xanchor="right", font=dict(size=11), bgcolor="rgba(0,0,0,0)"),
        showlegend=legenda, bargap=0.28,
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=BD, tickfont=dict(family=MONO, size=10, color=TER))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=BD, tickfont=dict(family=MONO, size=10, color=TER))
    fig = style_fig(fig)
    fig.update_layout(margin=dict(t=78 if sotto else 56, l=10, r=10, b=10))
    return fig


def mostra(fig):
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


@st.cache_resource(show_spinner="Addestro e verifico i modelli sulle tue sedute…")
def calcola(df):
    passo = M.modello_passo(df)
    rpe = M.modello_rpe(df)
    wfp = M.walk_forward_passo(df)
    wfr = M.walk_forward_rpe(df)
    lc = M.learning_curve_passo(df)
    return passo, rpe, wfp, wfr, lc


# =========================================================
# CALCOLI
# =========================================================
try:
    df = carica_dati()
    passo, rpe, wfp, wfr, lc = calcola(df)
    tr, te, ex = M.split_temporale(df)
    studio = pd.concat([tr, te])
    rf_c, rf_b = passo["contestuale"]["modello"], passo["base"]["modello"]

    y_te = passo["reale_test"]
    err = {"Banale": np.abs(y_te - passo["baseline"]), "Base": np.abs(y_te - passo["base"]["pred_test"]),
           "Contestuale": np.abs(y_te - passo["contestuale"]["pred_test"])}
    mae = {k: float(v.mean()) for k, v in err.items()}
    mae_wf = {k: float(wfp[f"Err {k}"].mean()) for k in ("Banale", "Base", "Contestuale")}
    d_te = M.bootstrap_diff(err["Contestuale"], err["Banale"])
    d_wf = M.bootstrap_diff(wfp["Err Contestuale"], wfp["Err Banale"])
    d_te_b = M.bootstrap_diff(err["Base"], err["Banale"])
    d_wf_b = M.bootstrap_diff(wfp["Err Base"], wfp["Err Banale"])
    batte = d_te[2] < 0 and d_wf[2] < 0  # migliore in modo netto su entrambe le verifiche
    auc_b, auc_c = M.auc_semplice(wfr["Reale"], wfr["Base"]), M.auc_semplice(wfr["Reale"], wfr["Contestuale"])

    alberi_te = np.array([t.predict(te[M.FEATURE_CONTESTO].values) for t in rf_c.estimators_])
    p10, p90 = np.percentile(alberi_te, 10, axis=0), np.percentile(alberi_te, 90, axis=0)

    header_block(
        "Modulo 04 — Analisi predittiva",
        "PREVISIONI PRE-SEDUTA",
        "Prima di fidarsi di un modello bisogna metterlo alla prova. Qui ogni modello viene confrontato con una stima banale, "
        "su sedute che non ha mai visto.",
        get_svg_url(SVG_ML), "Previsioni"
    )

    # =========================================================
    # HERO
    # =========================================================
    mx = max(mae.values())
    if batte:
        v_tag, v_col = "ADOTTABILE", GREEN
        v_txt = (f"Il modello contestuale sbaglia meno della stima banale sia sul test sia nella verifica a origine mobile: "
                 f"<strong>il contesto pre-seduta aggiunge informazione utile</strong>.")
    else:
        v_tag, v_col = "DA NON ADOTTARE (ANCORA)", AMBER
        v_txt = (f"Sul test la stima banale sbaglia di <strong>{mae['Banale']:.1f} s/km</strong>, il modello contestuale di "
                 f"<strong>{mae['Contestuale']:.1f}</strong>. Anche nella verifica a origine mobile ({len(wfp)} sedute) la differenza "
                 f"non è distinguibile dal caso. <strong>Con {len(studio)} sedute il modello non è ancora meglio della media</strong>: "
                 "è esattamente ciò che la verifica serve a scoprire prima di usarlo.")
    st.markdown(f"""
    <div class='px-hero'>
        <p class='px-eyebrow'>Verifica prima di adottare · N-of-1</p>
        <h2 class='px-title'>Si può stimare il passo di una corsa prima di partire?</h2>
        <p class='px-lead'>Due modelli Random Forest imparano dalle prime <strong>{len(tr)}</strong> sedute e prevedono le ultime
        <strong>{len(te)}</strong>, che non hanno mai visto. Usano solo informazioni note <strong>prima</strong> della corsa:
        carico, sonno, stress, lavoro e meteo. Il metro di paragone è la <strong>stima banale</strong>: dire sempre il passo medio.</p>
        <div class='px-grid'>
            {kpi("Stima banale", f"{mae['Banale']:.1f}", "errore medio sul test: dire sempre il passo medio", GREY, mae['Banale'] / mx * 100, "s/km")}
            {kpi("RF base", f"{mae['Base']:.1f}", "errore medio: solo km, dislivello, km dei 7 giorni", BLUE, mae['Base'] / mx * 100, "s/km")}
            {kpi("RF contestuale", f"{mae['Contestuale']:.1f}", "errore medio: + sonno, stress, lavoro, meteo", CYAN, mae['Contestuale'] / mx * 100, "s/km")}
            {kpi("Origine mobile", f"{mae_wf['Contestuale']:.1f} <small>vs</small> {mae_wf['Banale']:.1f}", f"contestuale contro banale su {len(wfp)} previsioni successive", BLUE, 100)}
        </div>
        <div class='px-verdict' style='--c:{v_col};'><span class='tag'>{v_tag}</span><div class='tx'>{v_txt}</div></div>
    </div>
    """, unsafe_allow_html=True)

    tabs = st.tabs(["Sintesi", "Dati e metodo", "Stima del passo", "Robustezza", "Seduta impegnativa", "Simulatore", "Limiti e conclusioni"])

    # =========================================================
    # 1 · SINTESI
    # =========================================================
    with tabs[0]:
        sezione("01", "Il confronto in un colpo d'occhio", "Errore medio assoluto del passo (s/km): più la barra è corta, meglio è.")
        fig = go.Figure()
        for nome in ("Banale", "Base", "Contestuale"):
            fig.add_trace(go.Bar(name={"Banale": "Stima banale", "Base": "RF base", "Contestuale": "RF contestuale"}[nome],
                                 x=["Test (ultime 12 sedute)", f"Origine mobile ({len(wfp)} sedute)"],
                                 y=[mae[nome], mae_wf[nome]], marker_color=COL[nome], marker_line_width=0,
                                 text=[f"{mae[nome]:.1f}", f"{mae_wf[nome]:.1f}"], textposition="outside",
                                 textfont=dict(family=MONO, size=11, color=SEC),
                                 hovertemplate="%{x}<br>%{y:.1f} s/km<extra>" + nome + "</extra>"))
        fig.update_layout(barmode="group", yaxis_title="s/km")
        mostra(lay(fig, 380, "Errore medio per modello e per tipo di verifica"))
        spiega("Ogni gruppo è una prova diversa. <strong>Test</strong>: il modello impara dalle prime sedute e prevede le ultime 12. "
               "<strong>Origine mobile</strong>: per ogni seduta dalla 31ª in poi il modello impara da tutte quelle precedenti e prevede la successiva, "
               "come succederebbe nell'uso reale.",
               f"In entrambe le prove la barra grigia (stima banale) è la più bassa o quasi. Il modello contestuale "
               f"({mae['Contestuale']:.1f} e {mae_wf['Contestuale']:.1f} s/km) fa meglio di quello base ({mae['Base']:.1f} e {mae_wf['Base']:.1f}): "
               "<strong>il contesto aiuta, ma non abbastanza da battere la media</strong>.")

        sezione("02", "In tre punti")
        p1 = ("<li><strong>Il modello contestuale è adottabile.</strong> Batte la stima banale in modo netto su entrambe le prove.</li>" if batte else
              f"<li><strong>Il modello non è ancora adottabile.</strong> Su {len(studio)} sedute nessun modello prevede il passo in modo "
              "distinguibile dal passo medio. Una dashboard che lo usasse darebbe un'impressione di precisione che i dati non sostengono.</li>")
        cb = mae["Contestuale"] < mae["Base"] and mae_wf["Contestuale"] < mae_wf["Base"]
        p2 = ("<li><strong>Il contesto conta più del solo carico.</strong> Aggiungere sonno, stress, lavoro e meteo riduce l'errore rispetto al "
              "modello base in entrambe le prove: è il segnale più interessante da seguire con più dati.</li>" if cb else
              "<li><strong>Il contesto non migliora in modo coerente.</strong> Il modello contestuale non batte quello base in entrambe le prove.</li>")
        st.markdown(f"""
        <ul class='px-list'>
            {p1}
            {p2}
            <li><strong>{"La seduta molto impegnativa (RPE ≥ 8) non è prevedibile dai dati pre-seduta." if auc_c < 0.65 else "La seduta molto impegnativa (RPE ≥ 8) è in parte prevedibile."}</strong>
            L'AUC nella verifica a origine mobile è {auc_c:.2f} (0.50 = come tirare a indovinare, 1 = perfetto).</li>
        </ul>
        """, unsafe_allow_html=True)

    # =========================================================
    # 2 · DATI E METODO
    # =========================================================
    with tabs[1]:
        sezione("01", "Le sedute in ordine di tempo", "Ogni punto è una corsa reale; il colore indica a cosa serve nella verifica.")
        fig = go.Figure()
        for nome, part, c in (("Training", tr, GREY), ("Test", te, CYAN), ("Test esterno", ex, BLUE)):
            if len(part):
                fig.add_trace(go.Scatter(x=part["Giorno"], y=part["Passo (s/km)"], mode="markers", name=f"{nome} · {len(part)}",
                                         marker=dict(size=9, color=c, line=dict(color=BG, width=1)),
                                         customdata=list(zip(part["Distanza (km)"], [M.fmt_passo(v) for v in part["Passo (s/km)"]])),
                                         hovertemplate="%{x|%d/%m/%Y}<br>%{customdata[1]}/km · %{customdata[0]:.1f} km<extra></extra>"))
        fig.add_vrect(x0=te["Giorno"].min() - pd.Timedelta(days=2), x1=te["Giorno"].max() + pd.Timedelta(days=2),
                      fillcolor=rgba(CYAN, .06), line_width=0)
        fig.update_yaxes(autorange="reversed", title="passo (s/km)")
        mostra(lay(fig, 360, "Passo di ogni seduta nel tempo", "più in alto = più veloce · banda azzurra = sedute di test"))
        spiega("L'asse verticale è invertito: i punti in alto sono le corse più veloci. La banda evidenziata contiene le ultime 12 sedute, "
               "che i modelli non vedono durante l'addestramento.",
               "Il passo oscilla in una fascia stretta, circa ±15 s/km, senza un trend marcato. Per questo la media è già una stima "
               "difficile da battere: c'è poca variabilità da spiegare.")

        sezione("02", "La procedura di verifica")
        st.markdown(f"""
        <div class='px-steps'>
            <div class='px-step'><div class='i'>01</div><div class='t'>Pulizia</div><div class='d'>Esclusa una corsa fuori dal periodo; FC non plausibili segnalate.</div></div>
            <div class='px-step'><div class='i'>02</div><div class='t'>Solo pre-seduta</div><div class='d'>FC, RPE e velocità della corsa non entrano mai come input.</div></div>
            <div class='px-step'><div class='i'>03</div><div class='t'>Split temporale</div><div class='d'>Prime {len(tr)} sedute per imparare, ultime {len(te)} per giudicare.</div></div>
            <div class='px-step'><div class='i'>04</div><div class='t'>Augmentation</div><div class='d'>Jitter σ = {M.SIGMA_REL} solo sul training, {M.N_COPIE} copie.</div></div>
            <div class='px-step'><div class='i'>05</div><div class='t'>Confronto</div><div class='d'>Ogni modello contro la stima banale, su test e origine mobile.</div></div>
        </div>
        """, unsafe_allow_html=True)

        c1, c2 = st.columns([1, 1.25])
        with c1:
            sezione("03", "Le variabili")
            righe = [{"Variabile": M.ETICHETTE[c], "Fonte": {"Ore Sonno": "auto-valutato", "Stress Lavoro": "auto-valutato",
                                                             "Temp (°C)": "Apple Weather", "Vento (km/h)": "Apple Weather",
                                                             "Ore Lavoro": "diario", "Km 7gg": "calcolato",
                                                             "Distanza (km)": "pianificato", "Dislivello (m)": "percorso"}[c],
                      "Base": "●" if c in M.FEATURE_BASE else "", "Contestuale": "●"} for c in M.FEATURE_CONTESTO]
            st.dataframe(pd.DataFrame(righe), hide_index=True, width="stretch", height=330)
        with c2:
            sezione("04", "Chi va con chi", "Correlazione tra variabili pre-seduta, passo e RPE (sedute dello studio).")
            cols = M.FEATURE_CONTESTO + ["Passo (s/km)", "RPE"]
            corr = studio[cols].corr().round(2)
            r_p = corr.loc[M.FEATURE_CONTESTO, "Passo (s/km)"].reindex(corr.loc[M.FEATURE_CONTESTO, "Passo (s/km)"].abs().sort_values(ascending=False).index)
            r_r = corr.loc[M.FEATURE_CONTESTO, "RPE"].reindex(corr.loc[M.FEATURE_CONTESTO, "RPE"].abs().sort_values(ascending=False).index)
            lab = [M.ETICHETTE.get(c, c) for c in cols]
            fig = go.Figure(go.Heatmap(z=corr.values, x=lab, y=lab, zmin=-1, zmax=1,
                                       colorscale=[[0, ORANGE], [0.5, BG2], [1, CYAN]], text=corr.values, texttemplate="%{text:.1f}",
                                       textfont=dict(size=9, family=MONO), xgap=2, ygap=2,
                                       hovertemplate="%{y} · %{x}<br>r = %{z:.2f}<extra></extra>", colorbar=dict(thickness=8, len=0.8)))
            fig.update_yaxes(autorange="reversed")
            mostra(lay(fig, 400, "Matrice di correlazione", legenda=False))
        spiega("Ogni cella è la correlazione tra due variabili: azzurro = crescono insieme, arancione = una sale quando l'altra scende, "
               "scuro = nessun legame lineare. Le ultime due righe sono i due bersagli: passo e RPE.",
               f"La correlazione più forte con il passo è con <strong>{M.ETICHETTE[r_p.index[0]].lower()}</strong> (r = {r_p.iloc[0]:+.2f}), "
               f"con l'RPE è con <strong>{M.ETICHETTE[r_r.index[0]].lower()}</strong> (r = {r_r.iloc[0]:+.2f}). "
               + ("Legami deboli: è coerente con il fatto che i modelli fatichino a battere la media." if max(abs(r_p.iloc[0]), abs(r_r.iloc[0])) < 0.4
                  else "C'è almeno un legame moderato da cui i modelli possono imparare."))
        warn(f"<strong>Pulizia documentata:</strong> esclusa la corsa del 12/01/2025 (fuori dal periodo di studio); "
             f"{int(df['FC anomala'].sum())} seduta con FC media non plausibile segnalata e non usata come input.")

    # =========================================================
    # 3 · STIMA DEL PASSO
    # =========================================================
    with tabs[2]:
        g = [d.strftime("%d/%m") for d in passo["giorni_test"]]
        sezione("01", "Previsto contro reale, seduta per seduta", "Le 12 sedute di test, mai viste dai modelli.")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=g, y=p90, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=g, y=p10, mode="lines", line=dict(width=0), fill="tonexty", fillcolor=rgba(CYAN, .12),
                                 name="Accordo tra gli alberi (10°–90°)", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=g, y=[passo["baseline"]] * len(g), mode="lines", name="Stima banale",
                                 line=dict(color=GREY, dash="dash", width=1.5), hovertemplate="%{y:.0f} s/km<extra>banale</extra>"))
        fig.add_trace(go.Scatter(x=g, y=passo["base"]["pred_test"], mode="lines+markers", name="RF base",
                                 line=dict(color=BLUE, width=1.5, dash="dot"), marker=dict(size=6),
                                 hovertemplate="%{y:.0f} s/km<extra>base</extra>"))
        fig.add_trace(go.Scatter(x=g, y=passo["contestuale"]["pred_test"], mode="lines+markers", name="RF contestuale",
                                 line=dict(color=CYAN, width=2.2), marker=dict(size=7),
                                 hovertemplate="%{y:.0f} s/km<extra>contestuale</extra>"))
        fig.add_trace(go.Scatter(x=g, y=y_te, mode="lines+markers", name="Reale",
                                 line=dict(color=INK, width=2.2), marker=dict(size=9, symbol="diamond"),
                                 hovertemplate="%{y:.0f} s/km<extra>reale</extra>"))
        fig.update_yaxes(autorange="reversed", title="passo (s/km)")
        mostra(lay(fig, 400, "Passo previsto e passo reale sul test", "più in alto = più veloce"))
        spiega("La linea bianca è il passo reale. La linea azzurra è la previsione del modello contestuale; la fascia intorno mostra "
               "quanto sono d'accordo i 400 alberi della foresta (stretta = alberi concordi, non = previsione sicura).",
               "Le previsioni restano vicine alla media e si muovono poco: il modello <strong>non riesce a seguire le variazioni</strong> "
               "da una seduta all'altra. Quando la seduta reale si allontana dalla media, l'errore cresce.")

        c1, c2 = st.columns(2)
        with c1:
            sezione("02", "Errore seduta per seduta")
            fig = go.Figure()
            fig.add_trace(go.Bar(x=g, y=err["Banale"], name="Stima banale", marker_color=GREY,
                                 hovertemplate="%{x}<br>%{y:.1f} s/km<extra>banale</extra>"))
            fig.add_trace(go.Bar(x=g, y=err["Contestuale"], name="RF contestuale", marker_color=CYAN,
                                 hovertemplate="%{x}<br>%{y:.1f} s/km<extra>contestuale</extra>"))
            fig.update_layout(barmode="group", yaxis_title="errore assoluto (s/km)")
            mostra(lay(fig, 340, "Quanto sbaglia ciascuno, per seduta"))
            vince = int((err["Contestuale"] < err["Banale"]).sum())
            spiega("Per ogni seduta di test: barra grigia = errore della media, barra azzurra = errore del modello contestuale.",
                   f"Il modello vince in <strong>{vince} sedute su {len(g)}</strong>. Gli errori più grandi capitano nelle stesse sedute "
                   "per entrambi: sono corse insolite che nessuna variabile pre-seduta anticipa.")
        with c2:
            sezione("03", "Calibrazione")
            lo_, hi_ = float(min(y_te.min(), passo["contestuale"]["pred_test"].min())) - 5, float(max(y_te.max(), passo["contestuale"]["pred_test"].max())) + 5
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=[lo_, hi_], y=[lo_, hi_], mode="lines", line=dict(color=TER, dash="dash", width=1),
                                     name="Previsione perfetta", hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=y_te, y=passo["contestuale"]["pred_test"], mode="markers+text", text=g, textposition="top center",
                                     textfont=dict(size=9, color=TER, family=MONO), name="RF contestuale",
                                     marker=dict(size=11, color=CYAN, line=dict(color=BG, width=1)),
                                     hovertemplate="reale %{x:.0f} · previsto %{y:.0f} s/km<extra></extra>"))
            fig.update_xaxes(title="reale (s/km)", range=[lo_, hi_])
            fig.update_yaxes(title="previsto (s/km)", range=[lo_, hi_])
            mostra(lay(fig, 340, "Previsto contro reale"))
            spiega("Se il modello fosse perfetto, tutti i punti starebbero sulla diagonale tratteggiata.",
                   "I punti formano una nuvola quasi orizzontale: le previsioni variano molto meno della realtà. "
                   "È il segno tipico di un modello che, con pochi dati, <strong>si rifugia vicino alla media</strong>.")

        c1, c2 = st.columns([1, 1.4])
        imp = passo["contestuale"]["importanze"]
        with c1:
            sezione("04", "Su cosa si appoggia")
            fig = go.Figure(go.Bar(x=imp.values[::-1] * 100, y=[M.ETICHETTE[i] for i in imp.index[::-1]], orientation="h",
                                   marker=dict(color=imp.values[::-1], colorscale=[[0, rgba(CYAN, .35)], [1, CYAN]]),
                                   text=[f"{v * 100:.0f}%" for v in imp.values[::-1]], textposition="outside",
                                   textfont=dict(family=MONO, size=10, color=SEC), hovertemplate="%{y}: %{x:.0f}%<extra></extra>"))
            fig.update_xaxes(title="importanza (%)", range=[0, imp.max() * 125])
            mostra(lay(fig, 360, "Importanza delle variabili (RF contestuale)", legenda=False))
        with c2:
            sezione("05", "Effetto di ogni variabile, una alla volta")
            top = list(imp.index[:3])
            fig = make_subplots(rows=1, cols=3, subplot_titles=[M.ETICHETTE[f] for f in top], horizontal_spacing=0.08)
            for i, f in enumerate(top, start=1):
                xg, yg = M.dipendenza_parziale(rf_c, M.FEATURE_CONTESTO, tr, f)
                fig.add_trace(go.Scatter(x=xg, y=yg, mode="lines", line=dict(color=CYAN, width=2.4, shape="spline"),
                                         fill="tozeroy", fillcolor=rgba(CYAN, .05), showlegend=False,
                                         hovertemplate=f"{M.ETICHETTE[f]}: %{{x:.1f}}<br>passo %{{y:.0f}} s/km<extra></extra>"), 1, i)
                fig.add_trace(go.Scatter(x=tr[f], y=[float(np.min(yg)) - 2] * len(tr), mode="markers", showlegend=False,
                                         marker=dict(symbol="line-ns-open", size=8, color=TER), hoverinfo="skip"), 1, i)
                fig.update_yaxes(autorange="reversed", row=1, col=i)
            fig.update_annotations(font=dict(size=11, color=SEC, family=MONO))
            mostra(lay(fig, 360, "Dipendenza parziale", "passo previsto muovendo una variabile, le altre ferme alla mediana", legenda=False))
        spiega("A sinistra: quanto il modello usa ciascuna variabile per decidere. A destra: come cambia il passo previsto quando si muove "
               "solo quella variabile (asse invertito: in alto = più veloce). Le tacche in basso mostrano dove cadono le sedute reali.",
               f"La variabile più usata è <strong>{M.ETICHETTE[imp.index[0]].lower()}</strong>: il modello prevede corse più lente quando la "
               "seduta è più lunga, un comportamento sensato. L'importanza descrive come il modello usa i dati, <strong>non un effetto causale</strong>.")

        if passo["n_est"]:
            sezione("06", f"Test esterno · {passo['n_est']} corse dopo il cut-off",
                    "Corse raccolte dopo aver chiuso il dataset: la verifica più severa.")
            a, b, c = st.columns(3)
            a.markdown(box(f"{passo['mae_baseline_est']:.1f}", "s/km · stima banale", GREY), unsafe_allow_html=True)
            b.markdown(box(f"{passo['base']['mae_est']:.1f}", "s/km · RF base", BLUE), unsafe_allow_html=True)
            c.markdown(box(f"{passo['contestuale']['mae_est']:.1f}", "s/km · RF contestuale", CYAN), unsafe_allow_html=True)
            st.dataframe(pd.DataFrame({
                "Giorno": [d.strftime("%d/%m/%Y") for d in passo["giorni_est"]],
                "Reale": [M.fmt_passo(v) for v in passo["reale_est"]],
                "RF contestuale": [M.fmt_passo(v) for v in passo["contestuale"]["pred_est"]],
                "RF base": [M.fmt_passo(v) for v in passo["base"]["pred_est"]],
                "Stima banale": [M.fmt_passo(passo["baseline"])] * passo["n_est"]}), hide_index=True, width="stretch")
            warn(f"Con <strong>{passo['n_est']} corse</strong> il test esterno è solo indicativo. Aggiungi le altre corse in "
                 "<code>CSV_TEST_EXTRA</code> (utils/data.py) per renderlo più solido.")

    # =========================================================
    # 4 · ROBUSTEZZA
    # =========================================================
    with tabs[3]:
        sezione("01", "Verifica a origine mobile", "Come se il modello fosse stato usato davvero, seduta dopo seduta.")
        fig = go.Figure()
        for nome in ("Banale", "Base", "Contestuale"):
            fig.add_trace(go.Scatter(x=wfp["Giorno"], y=wfp[f"MAE cum {nome}"], mode="lines+markers",
                                     name={"Banale": "Stima banale", "Base": "RF base", "Contestuale": "RF contestuale"}[nome],
                                     line=dict(color=COL[nome], width=2.4 if nome == "Contestuale" else 1.8,
                                               dash="dash" if nome == "Banale" else None),
                                     marker=dict(size=5), hovertemplate="%{x|%d/%m}<br>errore medio finora %{y:.1f} s/km<extra></extra>"))
        fig.update_yaxes(title="errore medio cumulato (s/km)")
        mostra(lay(fig, 380, "Errore medio accumulato nel tempo", f"dalla 31ª seduta: ogni previsione usa solo le sedute precedenti"))
        spiega("Per ogni seduta dalla 31ª in poi, il modello viene riaddestrato su tutte le sedute precedenti e prevede quella successiva. "
               "La linea mostra l'errore medio accumulato fino a quel giorno.",
               f"Alla fine l'errore medio è <strong>{mae_wf['Contestuale']:.1f} s/km</strong> per il contestuale, "
               f"<strong>{mae_wf['Banale']:.1f}</strong> per la stima banale e <strong>{mae_wf['Base']:.1f}</strong> per il base. "
               "Le linee si incrociano più volte: nessun modello è stabilmente migliore.")

        c1, c2 = st.columns(2)
        with c1:
            sezione("02", "La differenza è reale o è caso?")
            voci = [("Contestuale − banale · test", d_te, CYAN), ("Contestuale − banale · origine mobile", d_wf, CYAN),
                    ("Base − banale · test", d_te_b, BLUE), ("Base − banale · origine mobile", d_wf_b, BLUE)]
            fig = go.Figure()
            fig.add_vrect(x0=-50, x1=0, fillcolor=rgba(GREEN, .05), line_width=0)
            fig.add_vline(x=0, line_color=TER, line_width=1)
            for nome, (m, lo, hi, _), c in voci:
                fig.add_trace(go.Scatter(x=[m], y=[nome], mode="markers",
                                         error_x=dict(type="data", symmetric=False, array=[hi - m], arrayminus=[m - lo],
                                                      color=c, thickness=2, width=6),
                                         marker=dict(size=11, color=c, symbol="square"), showlegend=False,
                                         hovertemplate=f"{nome}<br>differenza %{{x:+.1f}} s/km<br>IC 95% [{lo:+.1f}, {hi:+.1f}]<extra></extra>"))
            rng_ = max(abs(v[1][1]) for v in voci) + 3, max(abs(v[1][2]) for v in voci) + 3
            fig.update_xaxes(title="differenza di errore medio (s/km)", range=[-rng_[0], rng_[1]])
            fig.update_yaxes(autorange="reversed")
            fig.add_annotation(x=-rng_[0] * 0.95, y=-0.6, text="← il modello è migliore", showarrow=False, xanchor="left",
                               font=dict(size=10, color=GREEN, family=MONO))
            mostra(lay(fig, 340, "Intervalli di confidenza al 95% (bootstrap)", legenda=False))
            spiega("Ogni riga confronta un modello con la stima banale. Il quadrato è la differenza di errore; la barra è l'intervallo "
                   "di confidenza ottenuto ricampionando le sedute 4.000 volte. A sinistra dello zero il modello è migliore.",
                   ("Almeno un intervallo sta tutto a sinistra dello zero: lì il miglioramento è netto. " if any(v[1][2] < 0 for v in voci) else
                    "Tutte le barre attraversano lo zero o stanno a destra: <strong>nessun miglioramento è statisticamente distinguibile "
                    "dal caso</strong>. ") + "Con 12–22 sedute di prova serve una differenza grande per essere certi.")
        with c2:
            sezione("03", "Più dati aiuterebbero?")
            fig = go.Figure()
            for nome in ("Banale", "Base", "Contestuale"):
                fig.add_trace(go.Scatter(x=lc["n"], y=lc[nome], mode="lines+markers",
                                         name={"Banale": "Stima banale", "Base": "RF base", "Contestuale": "RF contestuale"}[nome],
                                         line=dict(color=COL[nome], width=2.2, dash="dash" if nome == "Banale" else None, shape="spline"),
                                         marker=dict(size=6), hovertemplate="%{x} sedute<br>%{y:.1f} s/km<extra></extra>"))
            fig.update_xaxes(title="sedute di training usate (le più recenti)")
            fig.update_yaxes(title="errore sul test (s/km)")
            mostra(lay(fig, 340, "Curva di apprendimento"))
            spiega("Ogni punto addestra il modello su un numero diverso di sedute (le più recenti) e misura l'errore sullo stesso test.",
                   "La curva non scende in modo regolare: <strong>aggiungere sedute non migliora in modo costante</strong>. Con un solo "
                   "atleta il segnale è debole e rumoroso: servono più sedute o più atleti, come indicato tra gli sviluppi futuri.")

    # =========================================================
    # 5 · SEDUTA IMPEGNATIVA
    # =========================================================
    with tabs[4]:
        sezione("01", "Si può prevedere una seduta molto impegnativa?",
                "Bersaglio: RPE ≥ 8 a fine corsa. Modello: regressione logistica con le stesse variabili pre-seduta.")
        a, b, c, d = st.columns(4)
        a.markdown(box(f"{rpe['pos_train']}/{rpe['n_train']}", "sedute impegnative nel training", ORANGE), unsafe_allow_html=True)
        b.markdown(box(f"{rpe['pos_test']}/{rpe['n_test']}", "sedute impegnative nel test", ORANGE), unsafe_allow_html=True)
        c.markdown(box(f"{auc_b:.2f}", "AUC base · origine mobile", BLUE), unsafe_allow_html=True)
        d.markdown(box(f"{auc_c:.2f}", "AUC contestuale · origine mobile", CYAN), unsafe_allow_html=True)

        c1, c2 = st.columns(2)
        with c1:
            sezione("02", "Matrici di confusione sul test")
            fig = make_subplots(rows=1, cols=2, subplot_titles=["Base", "Contestuale"], horizontal_spacing=0.12)
            for i, nome in enumerate(("base", "contestuale"), start=1):
                r = rpe[nome]
                z = [[r["vn"], r["fp"]], [r["fn"], r["vp"]]]
                txt = [[f"{r['vn']}<br>normali ok", f"{r['fp']}<br>falsi allarmi"], [f"{r['fn']}<br>sfuggite", f"{r['vp']}<br>riconosciute"]]
                fig.add_trace(go.Heatmap(z=z, x=["prevista normale", "prevista impegnativa"], y=["reale normale", "reale impegnativa"],
                                         text=txt, texttemplate="%{text}", textfont=dict(size=11, family=MONO),
                                         colorscale=[[0, BG2], [1, BLUE if nome == "base" else CYAN]], showscale=False, xgap=3, ygap=3,
                                         hovertemplate="%{y} · %{x}: %{z}<extra></extra>"), 1, i)
                fig.update_yaxes(autorange="reversed", row=1, col=i, showticklabels=(i == 1))
            fig.update_annotations(font=dict(size=11, color=SEC, family=MONO))
            mostra(lay(fig, 340, f"Soglia 50% · {rpe['n_test']} sedute", legenda=False))
            spiega("Righe = cosa è successo davvero, colonne = cosa ha previsto il modello. La diagonale (normali ok, riconosciute) "
                   "sono le risposte giuste.",
                   f"Il contestuale riconosce {rpe['contestuale']['vp']} sedute impegnative su {rpe['pos_test']} ma con "
                   f"{rpe['contestuale']['fp']} falsi allarmi. Con soli {rpe['pos_test']} casi positivi, una seduta in più o in meno "
                   "cambia tutto il quadro.")
        with c2:
            sezione("03", "Curva ROC · origine mobile")
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=TER, dash="dash", width=1),
                                     name="Caso (AUC 0.50)", hoverinfo="skip"))
            for nome, c, a_ in (("Base", BLUE, auc_b), ("Contestuale", CYAN, auc_c)):
                fpr, tpr = M.roc_punti(wfr["Reale"], wfr[nome])
                fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", line=dict(color=c, width=2.4, shape="hv"),
                                         name=f"{nome} · AUC {a_:.2f}", hovertemplate="falsi allarmi %{x:.0%}<br>riconosciute %{y:.0%}<extra></extra>"))
            fig.update_xaxes(title="quota di falsi allarmi", range=[0, 1], tickformat=".0%")
            fig.update_yaxes(title="quota di impegnative riconosciute", range=[0, 1.02], tickformat=".0%")
            mostra(lay(fig, 340, f"{len(wfr)} previsioni successive, {int(wfr['Reale'].sum())} impegnative"))
            spiega("La curva mostra cosa succede cambiando la soglia: più in alto e a sinistra = modello migliore. "
                   "La diagonale è il risultato di chi tira a indovinare.",
                   f"Le curve restano vicine alla diagonale (AUC {auc_b:.2f} e {auc_c:.2f}): <strong>dai dati pre-seduta non si riesce "
                   "a capire in anticipo se una corsa sarà molto faticosa</strong>.")

        sezione("04", "Probabilità stimata per ogni seduta di test")
        g = [d.strftime("%d/%m") for d in rpe["giorni_test"]]
        fig = go.Figure(go.Bar(x=g, y=rpe["contestuale"]["proba_test"] * 100,
                               marker_color=[ORANGE if v else rgba(SEC, .35) for v in rpe["reale_test"]],
                               customdata=rpe["rpe_test"], text=[f"RPE {int(v)}" for v in rpe["rpe_test"]], textposition="outside",
                               textfont=dict(family=MONO, size=10, color=TER),
                               hovertemplate="%{x}<br>probabilità %{y:.0f}%<br>RPE reale %{customdata}<extra></extra>"))
        fig.add_hline(y=50, line_dash="dash", line_color=TER, annotation_text="soglia 50%", annotation_font=dict(color=TER, size=10))
        fig.update_yaxes(range=[0, 110], title="probabilità (%)")
        mostra(lay(fig, 320, "Barre arancioni = sedute davvero impegnative", legenda=False))
        spiega("Ogni barra è la probabilità, stimata prima della corsa, che la seduta risulti molto impegnativa. Sopra la barra c'è l'RPE reale.",
               "Le barre arancioni non sono sistematicamente più alte delle grigie: il modello <strong>non separa</strong> le sedute "
               "impegnative da quelle normali.")

        coef = rpe["contestuale"]["coef"]
        fig = go.Figure(go.Bar(x=coef.values, y=[M.ETICHETTE[i] for i in coef.index], orientation="h",
                               marker_color=[ORANGE if v > 0 else CYAN for v in coef.values],
                               hovertemplate="%{y}: %{x:+.2f}<extra></extra>"))
        fig.add_vline(x=0, line_color=TER, line_width=1)
        fig.update_xaxes(title="coefficiente standardizzato")
        mostra(lay(fig, 320, "Coefficienti della logistica (contestuale)", "verso destra = più probabilità di seduta impegnativa", legenda=False))
        spiega("Ogni barra dice in che direzione la variabile sposta la probabilità, a parità delle altre. Le variabili sono standardizzate, "
               "quindi le lunghezze sono confrontabili.",
               "Con prestazioni vicine al caso, questi coefficienti <strong>non vanno interpretati come fattori di rischio</strong>: "
               "descrivono solo come il modello ha cercato di adattarsi a pochi esempi.")

    # =========================================================
    # 6 · SIMULATORE
    # =========================================================
    with tabs[5]:
        sezione("01", "Simulatore pre-seduta",
                f"Strumento di consulenza: ricorda che l'errore tipico è circa {mae['Contestuale']:.0f} s/km.")
        med = studio[M.FEATURE_CONTESTO].median()
        s1, s2 = st.columns(2)
        with s1:
            km = st.slider("Km previsti", 2.0, 15.0, float(round(med["Distanza (km)"] * 2) / 2), 0.5)
            disl = st.slider("Dislivello previsto (m)", 0, 60, int(med["Dislivello (m)"]), 1)
            km7 = st.slider("Km corsi nei 7 giorni prima", 0.0, 30.0, float(round(med["Km 7gg"] * 2) / 2), 0.5)
            lav = st.radio("Hai lavorato prima della corsa?", ["No", "Sì (circa 3.5 h)"],
                           index=1 if med["Ore Lavoro"] > 0 else 0, horizontal=True)
        with s2:
            temp = st.slider("Temperatura (°C)", -5.0, 40.0, float(round(med["Temp (°C)"] * 2) / 2), 0.5)
            vento = st.slider("Vento (km/h)", 0.0, 30.0, float(round(med["Vento (km/h)"] * 2) / 2), 0.5)
            sonno = st.slider("Ore di sonno", 4.0, 9.0, float(round(med["Ore Sonno"] * 4) / 4), 0.25)
            stress = st.slider("Stress (auto-valutato)", 1.0, 10.0, float(round(med["Stress Lavoro"], 1)), 0.1)
        val = {"Distanza (km)": km, "Dislivello (m)": disl, "Km 7gg": km7, "Temp (°C)": temp, "Vento (km/h)": vento,
               "Ore Sonno": sonno, "Stress Lavoro": stress, "Ore Lavoro": 3.5 if lav.startswith("Sì") else 0.0}
        sim = M.simula(passo, rpe, val)
        fuori = [M.ETICHETTE[c] for c in M.FEATURE_CONTESTO if not (studio[c].min() <= val[c] <= studio[c].max())]

        a, b, c, d = st.columns(4)
        a.markdown(box(M.fmt_passo(sim["passo"]), "passo stimato /km", CYAN), unsafe_allow_html=True)
        b.markdown(box(f"{M.fmt_passo(sim['passo_p10'])}–{M.fmt_passo(sim['passo_p90'])}", "accordo tra gli alberi", BLUE), unsafe_allow_html=True)
        c.markdown(box(M.fmt_passo(passo["baseline"]), "stima banale (media)", GREY), unsafe_allow_html=True)
        pc = sim["p_rpe_alto"]
        d.markdown(box(f"{pc:.0f}%", "probabilità RPE ≥ 8", ORANGE if pc >= 50 else SEC), unsafe_allow_html=True)
        if fuori:
            warn(f"<strong>Fuori dal range delle tue sedute:</strong> {', '.join(fuori)}. Il modello sta estrapolando: stima poco affidabile.")

        c1, c2 = st.columns([1.3, 1])
        with c1:
            sezione("02", "Cosa sposta la stima")
            p0, sens = M.sensibilita(rf_c, M.FEATURE_CONTESTO, val, studio[M.FEATURE_CONTESTO].std())
            lab = [M.ETICHETTE[v] for v in sens["Variabile"]]
            fig = go.Figure()
            fig.add_trace(go.Bar(y=lab, x=sens["meno"], orientation="h", name="variabile −1 dev. std", marker_color=BLUE,
                                 hovertemplate="%{y} più bassa: %{x:+.1f} s/km<extra></extra>"))
            fig.add_trace(go.Bar(y=lab, x=sens["piu"], orientation="h", name="variabile +1 dev. std", marker_color=CYAN,
                                 hovertemplate="%{y} più alta: %{x:+.1f} s/km<extra></extra>"))
            fig.add_vline(x=0, line_color=TER, line_width=1)
            fig.update_layout(barmode="overlay")
            fig.update_xaxes(title="variazione del passo stimato (s/km) · + = più lento")
            mostra(lay(fig, 360, "Sensibilità dello scenario (tornado)"))
            spiega("Partendo dallo scenario impostato, ogni variabile viene spostata di una deviazione standard in su (azzurro) e in giù (blu). "
                   "La barra mostra di quanto cambierebbe il passo stimato.",
                   "Le variabili in cima sono quelle a cui la stima di oggi è più sensibile. Se le barre sono corte, "
                   "il modello non cambia idea: <strong>la stima resta vicina alla media qualunque cosa tu imposti</strong>.")
        with c2:
            sezione("03", "Cosa dicono i singoli alberi")
            X = pd.DataFrame([[val[c] for c in M.FEATURE_CONTESTO]], columns=M.FEATURE_CONTESTO)
            alberi = np.array([t.predict(X.values)[0] for t in rf_c.estimators_])
            fig = go.Figure(go.Histogram(x=alberi, nbinsx=24, marker_color=rgba(CYAN, .55), marker_line=dict(color=CYAN, width=1),
                                         hovertemplate="%{x:.0f} s/km: %{y} alberi<extra></extra>"))
            fig.add_vline(x=sim["passo"], line_color=CYAN, line_width=2, annotation_text="media foresta",
                          annotation_font=dict(color=CYAN, size=10))
            fig.add_vline(x=passo["baseline"], line_color=GREY, line_dash="dash", annotation_text="stima banale",
                          annotation_position="bottom right", annotation_font=dict(color=TER, size=10))
            fig.update_xaxes(title="passo previsto (s/km)")
            fig.update_yaxes(title="numero di alberi")
            mostra(lay(fig, 360, "Distribuzione delle 400 previsioni", legenda=False))
            spiega("Ognuno dei 400 alberi fa la sua previsione; la stima finale è la loro media.",
                   "Una distribuzione stretta indica alberi concordi, <strong>non</strong> una previsione affidabile: "
                   "sul test gli errori reali sono più grandi di questa dispersione.")

    # =========================================================
    # 7 · LIMITI E CONCLUSIONI
    # =========================================================
    with tabs[6]:
        sezione("01", "Limiti")
        st.markdown(f"""
        <div class='px-grid'>
            {kpi("Disegno", "N-of-1", "Un solo atleta: i risultati descrivono questo corridore, non si generalizzano.", CYAN)}
            {kpi("Campione", f"{len(studio)}", f"sedute di studio, di cui {len(te)} di test: stime instabili, intervalli larghi.", AMBER)}
            {kpi("Misure", "Auto-valutate", "Sonno e stress riportati dall'atleta; meteo trascritto da Apple Weather.", BLUE)}
            {kpi("Interpretazione", "Associazioni", "Importanze e coefficienti non sono effetti causali.", ORANGE)}
        </div>
        """, unsafe_allow_html=True)

        sezione("02", "Cosa si può dire, e cosa no")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"""
            <ul class='px-list'>
                <li><strong>Sì:</strong> la procedura di verifica (split temporale, origine mobile, baseline, bootstrap) mostra che il modello
                <strong>non va ancora adottato</strong> per guidare l'allenamento.</li>
                <li><strong>Sì:</strong> il modello contestuale sbaglia meno di quello base, un indizio che le condizioni pre-seduta contano.</li>
                <li><strong>Sì:</strong> la dashboard rende la verifica trasparente e ripetibile ogni volta che si aggiungono sedute.</li>
            </ul>""", unsafe_allow_html=True)
        with c2:
            st.markdown(f"""
            <ul class='px-list'>
                <li><strong>No:</strong> non si può dire quali fattori <em>causano</em> un passo più lento.</li>
                <li><strong>No:</strong> non si stima il rischio di infortunio: nel periodo non ci sono infortuni registrati.</li>
                <li><strong>No:</strong> i risultati non valgono per altri atleti senza una nuova verifica.</li>
            </ul>""", unsafe_allow_html=True)
        warn("Questa pagina è un supporto alla pianificazione e non sostituisce il parere di un allenatore o di un medico.")

except Exception as e:
    st.error(f"Errore nel calcolo dei modelli: {e}")
