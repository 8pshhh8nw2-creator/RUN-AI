import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.style import carica_css
from utils.data import carica_dati
from utils.components import header_block, get_svg_url, style_fig, SVG_ML
from utils.sidebar import sidebar_comune
from utils import ml_tesi as M

# 1. Configurazione pagina
st.set_page_config(page_title="Previsioni pre-seduta", layout="wide")
carica_css()

# 2. Stato base
if 'dati' not in st.session_state or st.session_state.dati is None:
    st.session_state.dati = carica_dati()
for k, v in (('device_connected', False), ('diario_note', []), ('analisi_fatta', False), ('risultati_analisi', {})):
    if k not in st.session_state:
        st.session_state[k] = v

# 3. Sidebar comune (i filtri non si applicano qui: la verifica usa sempre tutto il dataset)
sidebar_comune()

BG_DARK2, BD = "#0E1420", "#202B3D"
TXT_PRI, TXT_SEC, TXT_TER = "#FFFFFF", "#B8C2D0", "#8792A3"
C_CYAN, C_BLUE, C_AMBER, C_ORANGE, C_GREEN, C_GREY = "#00E5FF", "#5B8CFF", "#FFB020", "#FF6A3D", "#00F5A0", "#5A6573"

header_block(
    "Modulo 04 — Le previsioni",
    "PREVISIONI PRE-SEDUTA",
    "Prima di fidarsi di un modello, bisogna verificarlo: questa pagina mostra se i modelli battono davvero una stima banale.",
    get_svg_url(SVG_ML), "Previsioni"
)

st.markdown(f"""
<style>
@keyframes mlxReveal {{ from {{ opacity:0; transform:translateY(12px); }} to {{ opacity:1; transform:translateY(0); }} }}
.mlx-hero {{ background: linear-gradient(135deg, {BG_DARK2} 0%, #101A2E 100%); border:1px solid {BD}; border-radius:18px; padding:26px 30px; margin:6px 0 22px 0; animation: mlxReveal .6s ease-out; }}
.mlx-eyebrow {{ font-family:'JetBrains Mono', monospace; font-size:.72rem; letter-spacing:.14em; text-transform:uppercase; color:{TXT_TER}; font-weight:700; margin:0 0 8px 0; }}
.mlx-hero-title {{ font-family:'Inter', sans-serif; font-weight:700; font-size:1.45rem; color:{TXT_PRI}; margin:0 0 6px 0; }}
.mlx-hero-msg {{ font-family:'Inter', sans-serif; color:{TXT_SEC}; font-size:.95rem; line-height:1.6; margin:0 0 18px 0; }}
.mlx-grid {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap:14px; }}
.mlx-card {{ background: rgba(255,255,255,0.025); border:1px solid {BD}; border-top:3px solid var(--c, {BD}); border-radius:12px; padding:14px 16px; animation: mlxReveal .7s ease-out both; }}
.mlx-card .v {{ font-family:'JetBrains Mono', monospace; font-weight:700; font-size:1.55rem; color: var(--c, {TXT_PRI}); }}
.mlx-card .l {{ font-family:'Inter', sans-serif; font-size:.82rem; color:{TXT_SEC}; margin-top:6px; line-height:1.45; }}
.mlx-section-head {{ display:flex; align-items:baseline; gap:14px; margin: 24px 0 12px 0; }}
.mlx-section-head h3 {{ margin:0; font-family:'Inter',sans-serif; font-weight:700; color:{TXT_PRI}; font-size:1.12rem; }}
.mlx-section-head .rule {{ flex:1; height:1px; background: linear-gradient(90deg, {BD} 0%, transparent 100%); align-self:center; }}
.mlx-insight {{ border-left:3px solid var(--ic, {C_CYAN}); background: rgba(255,255,255,0.02); padding:12px 16px; border-radius:0 8px 8px 0; margin-top:10px; font-family:'Inter',sans-serif; font-size:.93rem; color:{TXT_SEC}; line-height:1.6; }}
.mlx-insight strong {{ color:{TXT_PRI}; }}
.mlx-box {{ background: rgba(255,255,255,0.03); border:1px solid var(--c, {BD}); border-radius:12px; padding:14px 16px; text-align:center; }}
.mlx-box .n {{ font-family:'JetBrains Mono', monospace; font-size:1.9rem; font-weight:700; color: var(--c, {TXT_PRI}); }}
.mlx-box .t {{ font-family:'Inter',sans-serif; font-size:.84rem; color:{TXT_SEC}; line-height:1.4; margin-top:4px; }}
.mlx-note {{ font-family:'Inter',sans-serif; font-size:.76rem; color:{TXT_TER}; }}
</style>
""", unsafe_allow_html=True)


def sezione(t):
    st.markdown(f"<div class='mlx-section-head'><h3>{t}</h3><div class='rule'></div></div>", unsafe_allow_html=True)


def nota(html, c=C_CYAN):
    st.markdown(f"<div class='mlx-insight' style='--ic:{c};'>{html}</div>", unsafe_allow_html=True)


def card(v, l, c):
    return f"<div class='mlx-card' style='--c:{c};'><div class='v'>{v}</div><div class='l'>{l}</div></div>"


def box(n, t, c):
    return f"<div class='mlx-box' style='--c:{c};'><div class='n'>{n}</div><div class='t'>{t}</div></div>"


@st.cache_resource
def calcola(df):
    return M.modello_passo(df), M.modello_rpe(df)


try:
    df = carica_dati()
    passo, rpe = calcola(df)
    tr, te, ex = M.split_temporale(df)

    mae_b, mae_c, mae_0 = passo["base"]["mae_test"], passo["contestuale"]["mae_test"], passo["mae_baseline_test"]
    batte = mae_c < mae_0
    acc_c, acc_0 = rpe["contestuale"]["acc_test"], rpe["acc_baseline_test"]

    # ---------------- HERO ----------------
    verdetto = ("Il modello contestuale batte la stima banale sul test." if batte else
                "Sul test nessun modello batte la stima banale: <strong>con questi dati non va adottato</strong>.")
    st.markdown(f"""
    <div class='mlx-hero'>
        <p class='mlx-eyebrow'>Verifica prima di adottare</p>
        <h2 class='mlx-hero-title'>{len(tr) + len(te)} sedute reali · split temporale · solo dati pre-seduta</h2>
        <p class='mlx-hero-msg'>I modelli imparano dalle prime {len(tr)} sedute e vengono giudicati sulle ultime {len(te)}, che non hanno mai visto.
        Il confronto è sempre con una stima banale (la media del passo, o la risposta più frequente). {verdetto}</p>
        <div class='mlx-grid'>
            {card(f"{mae_0:.1f} s/km", "Errore medio della stima banale (media del passo di training)", C_GREY)}
            {card(f"{mae_b:.1f} s/km", "Errore medio del Random Forest <strong>base</strong> (solo carico)", C_BLUE)}
            {card(f"{mae_c:.1f} s/km", "Errore medio del Random Forest <strong>contestuale</strong> (carico + condizione + meteo)", C_GREEN if batte else C_AMBER)}
            {card(f"{rpe['pos_test']} su {rpe['n_test']}", "Sedute del test con RPE ≥ 8 (molto impegnative)", C_ORANGE)}
        </div>
    </div>
    """, unsafe_allow_html=True)

    t1, t2, t3, t4, t5 = st.tabs(["Come è costruita la verifica", "Stima del passo", "Seduta impegnativa (RPE ≥ 8)",
                                  "Simulatore pre-seduta", "Limiti"])

    # =========================================================
    # TAB 1 — DISEGNO
    # =========================================================
    with t1:
        sezione("Le sedute, in ordine di tempo")
        nota("Ogni barra è una corsa. Il modello si allena solo sul passato (grigio) e viene valutato sul futuro (azzurro). "
             "Le corse dopo il 24/09/2026 sono un <strong>test esterno</strong>: raccolte dopo aver chiuso il dataset.")
        colori = {"train": C_GREY, "test": C_CYAN, "est": C_BLUE}
        fig = go.Figure()
        for nome, part, c in (("Training", tr, colori["train"]), ("Test (ultime 12)", te, colori["test"]), ("Test esterno", ex, colori["est"])):
            if len(part):
                fig.add_trace(go.Bar(x=part["Giorno"], y=part["Distanza (km)"], name=f"{nome} · {len(part)}", marker_color=c,
                                     hovertemplate="%{x|%d/%m/%Y}<br>%{y:.1f} km<extra></extra>"))
        fig.update_layout(height=300, title="Km per seduta, colorati per insieme", yaxis_title="km", bargap=0.35,
                          legend=dict(orientation="h", y=1.12, x=0))
        st.plotly_chart(style_fig(fig), use_container_width=True)

        sezione("Cosa entra nei modelli")
        righe = []
        for c in M.FEATURE_CONTESTO:
            righe.append({"Variabile": M.ETICHETTE[c], "Nota prima della corsa?": "sì",
                          "Modello base": "✓" if c in M.FEATURE_BASE else "", "Modello contestuale": "✓"})
        st.dataframe(pd.DataFrame(righe), hide_index=True, use_container_width=True)
        nota("<strong>Esclusi di proposito:</strong> FC, RPE e velocità della seduta si conoscono solo <em>dopo</em> la corsa. "
             "Usarli come input renderebbe la previsione inutile (e i risultati falsamente buoni).", C_AMBER)
        nota(f"<strong>Augmentation:</strong> jitter gaussiano multivariato (σ relativo = {M.SIGMA_REL}, {M.N_COPIE} copie) "
             "applicato <strong>solo al training</strong>; il test resta fatto di sole sedute reali. "
             f"<strong>Pulizia:</strong> esclusa una corsa fuori dal periodo di studio; {int(df['FC anomala'].sum())} FC media "
             "non plausibile segnalata (non usata dai modelli).", C_CYAN)

    # =========================================================
    # TAB 2 — PASSO
    # =========================================================
    with t2:
        sezione("Passo previsto contro passo reale, sulle sedute di test")
        g = [d.strftime("%d/%m") for d in passo["giorni_test"]]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=g, y=passo["reale_test"], mode="lines+markers", name="Reale",
                                 line=dict(color=TXT_PRI, width=2), marker=dict(size=8)))
        fig.add_trace(go.Scatter(x=g, y=passo["contestuale"]["pred_test"], mode="lines+markers", name="RF contestuale",
                                 line=dict(color=C_CYAN, width=2), marker=dict(size=7)))
        fig.add_trace(go.Scatter(x=g, y=passo["base"]["pred_test"], mode="lines+markers", name="RF base",
                                 line=dict(color=C_BLUE, width=1.5, dash="dot"), marker=dict(size=6)))
        fig.add_hline(y=passo["baseline"], line_dash="dash", line_color=C_GREY,
                      annotation_text=f"stima banale {M.fmt_passo(passo['baseline'])}/km", annotation_font_color=TXT_TER)
        fig.update_traces(hovertemplate="%{x}<br>%{y:.0f} s/km<extra></extra>")
        fig.update_layout(height=380, title="Passo (s/km): più in basso = più veloce", yaxis=dict(autorange="reversed", title="s/km"),
                          legend=dict(orientation="h", y=1.12, x=0))
        st.plotly_chart(style_fig(fig), use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            nomi = ["Stima banale", "RF base", "RF contestuale"]
            vals = [mae_0, mae_b, mae_c]
            figm = go.Figure(go.Bar(x=vals, y=nomi, orientation="h", marker_color=[C_GREY, C_BLUE, C_CYAN],
                                    text=[f"{v:.1f} s/km" for v in vals], textposition="auto"))
            figm.update_traces(hovertemplate="%{y}: %{x:.1f} s/km<extra></extra>")
            figm.update_layout(height=260, title="Errore medio assoluto sul test (più corto = meglio)", xaxis_title="s/km")
            st.plotly_chart(style_fig(figm), use_container_width=True)
        with c2:
            imp = passo["contestuale"]["importanze"]
            figi = go.Figure(go.Bar(x=imp.values * 100, y=[M.ETICHETTE[i] for i in imp.index], orientation="h",
                                    marker_color=C_CYAN, text=[f"{v * 100:.0f}%" for v in imp.values], textposition="auto"))
            figi.update_traces(hovertemplate="%{y}: %{x:.0f}%<extra></extra>")
            figi.update_layout(height=260, title="Su cosa si appoggia il RF contestuale", yaxis=dict(autorange="reversed"),
                               xaxis_title="importanza (%)")
            st.plotly_chart(style_fig(figi), use_container_width=True)

        if batte:
            nota(f"Il RF contestuale sbaglia in media di <strong>{mae_c:.1f} s/km</strong> contro <strong>{mae_0:.1f}</strong> della stima banale: "
                 "il contesto aggiunge informazione utile.", C_GREEN)
        else:
            nota(f"<strong>Risultato chiave:</strong> la stima banale sbaglia di <strong>{mae_0:.1f} s/km</strong>, il RF contestuale di "
                 f"<strong>{mae_c:.1f}</strong> e quello base di <strong>{mae_b:.1f}</strong>. Con {len(tr)} sedute di training i modelli "
                 "non riescono a fare meglio della media: è esattamente ciò che una verifica serve a scoprire <em>prima</em> di usarli. "
                 "Il contestuale fa comunque meglio del base: il contesto aiuta, ma non basta.", C_AMBER)
        nota("L'importanza delle variabili descrive come il modello usa i dati, <strong>non</strong> un rapporto di causa-effetto.", C_GREY)

        if passo["n_est"]:
            sezione(f"Test esterno ({passo['n_est']} corse dopo il cut-off)")
            ge = [d.strftime("%d/%m") for d in passo["giorni_est"]]
            ca, cb, cc = st.columns(3)
            ca.markdown(box(f"{passo['mae_baseline_est']:.1f}", "s/km · stima banale", C_GREY), unsafe_allow_html=True)
            cb.markdown(box(f"{passo['base']['mae_est']:.1f}", "s/km · RF base", C_BLUE), unsafe_allow_html=True)
            cc.markdown(box(f"{passo['contestuale']['mae_est']:.1f}", "s/km · RF contestuale", C_CYAN), unsafe_allow_html=True)
            dfe = pd.DataFrame({"Giorno": ge, "Reale": [M.fmt_passo(v) for v in passo["reale_est"]],
                                "RF contestuale": [M.fmt_passo(v) for v in passo["contestuale"]["pred_est"]],
                                "RF base": [M.fmt_passo(v) for v in passo["base"]["pred_est"]]})
            st.dataframe(dfe, hide_index=True, use_container_width=True)
            nota(f"Con {passo['n_est']} corse il test esterno è solo indicativo: un errore medio su così pochi casi cambia molto da una corsa all'altra.", C_GREY)

    # =========================================================
    # TAB 3 — RPE ALTO
    # =========================================================
    with t3:
        sezione("Si può prevedere, prima di partire, una seduta molto impegnativa?")
        nota(f"Una seduta è 'molto impegnativa' se a fine corsa l'RPE è <strong>8 o più</strong>. Nel training sono "
             f"<strong>{rpe['pos_train']} su {rpe['n_train']}</strong>, nel test <strong>{rpe['pos_test']} su {rpe['n_test']}</strong>. "
             "Modello: regressione logistica con pesi bilanciati, stesse variabili pre-seduta del passo.")

        for nome, etich, col in (("base", "Modello base", C_BLUE), ("contestuale", "Modello contestuale", C_CYAN)):
            r = rpe[nome]
            st.markdown(f"<p style='color:#fff; font-weight:700; font-family:Inter,sans-serif; margin:16px 0 8px 0;'>{etich} "
                        f"<span class='mlx-note'>· accuratezza {r['acc_test'] * 100:.0f}% (stima banale {acc_0 * 100:.0f}%)</span></p>",
                        unsafe_allow_html=True)
            a, b, c, d = st.columns(4)
            a.markdown(box(r["vp"], "impegnative<br>riconosciute", C_GREEN), unsafe_allow_html=True)
            b.markdown(box(r["fn"], "impegnative<br>sfuggite", C_ORANGE), unsafe_allow_html=True)
            c.markdown(box(r["fp"], "falsi allarmi", C_AMBER), unsafe_allow_html=True)
            d.markdown(box(r["vn"], "normali<br>riconosciute", col), unsafe_allow_html=True)

        sezione("Probabilità stimata, seduta per seduta")
        g = [d.strftime("%d/%m") for d in rpe["giorni_test"]]
        fig = go.Figure()
        fig.add_trace(go.Bar(x=g, y=rpe["contestuale"]["proba_test"] * 100, name="Probabilità (contestuale)",
                             marker_color=[C_ORANGE if v else C_GREY for v in rpe["reale_test"]],
                             customdata=rpe["rpe_test"], hovertemplate="%{x}<br>Probabilità %{y:.0f}%<br>RPE reale %{customdata}<extra></extra>"))
        fig.add_hline(y=50, line_dash="dash", line_color=TXT_TER, annotation_text="soglia 50%", annotation_font_color=TXT_TER)
        fig.update_layout(height=320, title="Barre arancioni = sedute davvero impegnative (RPE ≥ 8)",
                          yaxis=dict(range=[0, 100], title="%"), showlegend=False)
        st.plotly_chart(style_fig(fig), use_container_width=True)

        coef = rpe["contestuale"]["coef"]
        figc = go.Figure(go.Bar(x=coef.values, y=[M.ETICHETTE[i] for i in coef.index], orientation="h",
                                marker_color=[C_ORANGE if v > 0 else C_CYAN for v in coef.values]))
        figc.add_vline(x=0, line_color="#E8ECF2", line_width=1)
        figc.update_traces(hovertemplate="%{y}: %{x:+.2f}<extra></extra>")
        figc.update_layout(height=300, title="Coefficienti standardizzati (destra = più probabilità di seduta impegnativa)",
                           xaxis_title="coefficiente")
        st.plotly_chart(style_fig(figc), use_container_width=True)
        nota(f"Con soli <strong>{rpe['pos_test']} casi positivi</strong> nel test, ogni seduta sposta l'accuratezza di circa "
             f"{100 / max(rpe['n_test'], 1):.0f} punti: i numeri vanno letti come esplorativi, non come prestazioni stabili.", C_AMBER)

    # =========================================================
    # TAB 4 — SIMULATORE
    # =========================================================
    with t4:
        sezione("Simulatore pre-seduta")
        nota("Imposta le condizioni che conosci <strong>prima</strong> di uscire. Il simulatore mostra cosa stimano i modelli contestuali, "
             "con l'intervallo tra gli alberi della foresta. È uno strumento di consulenza, non un verdetto: "
             f"ricorda che sul test l'errore medio è circa <strong>{mae_c:.0f} s/km</strong>.", C_CYAN)
        studio = pd.concat([tr, te])
        med = studio[M.FEATURE_CONTESTO].median()
        s1, s2 = st.columns(2)
        with s1:
            km = st.slider("Km previsti", 2.0, 15.0, float(round(med["Distanza (km)"], 1)), 0.5)
            disl = st.slider("Dislivello previsto (m)", 0, 60, int(med["Dislivello (m)"]), 1)
            km7 = st.slider("Km corsi nei 7 giorni prima", 0.0, 30.0, float(round(med["Km 7gg"], 1)), 0.5)
            lav = st.radio("Hai lavorato prima della corsa?", ["No", "Sì (circa 3.5 h)"],
                           index=1 if med["Ore Lavoro"] > 0 else 0, horizontal=True)
        with s2:
            temp = st.slider("Temperatura (°C)", -5.0, 40.0, float(round(med["Temp (°C)"], 1)), 0.5)
            vento = st.slider("Vento (km/h)", 0.0, 30.0, float(round(med["Vento (km/h)"], 1)), 0.5)
            sonno = st.slider("Ore di sonno", 4.0, 9.0, float(round(med["Ore Sonno"] * 4) / 4), 0.25)
            stress = st.slider("Stress (auto-valutato)", 1.0, 10.0, float(round(med["Stress Lavoro"], 1)), 0.1)

        val = {"Distanza (km)": km, "Dislivello (m)": disl, "Km 7gg": km7, "Temp (°C)": temp, "Vento (km/h)": vento,
               "Ore Sonno": sonno, "Stress Lavoro": stress, "Ore Lavoro": 3.5 if lav.startswith("Sì") else 0.0}
        sim = M.simula(passo, rpe, val)
        fuori = [M.ETICHETTE[c] for c in M.FEATURE_CONTESTO
                 if not (studio[c].min() <= val[c] <= studio[c].max())]

        a, b, c = st.columns(3)
        a.markdown(box(f"{M.fmt_passo(sim['passo'])}", "passo stimato /km", C_CYAN), unsafe_allow_html=True)
        b.markdown(box(f"{M.fmt_passo(sim['passo_p10'])}–{M.fmt_passo(sim['passo_p90'])}", "intervallo tra gli alberi (10°–90° pct)", C_BLUE),
                   unsafe_allow_html=True)
        pc = sim["p_rpe_alto"]
        c.markdown(box(f"{pc:.0f}%", "probabilità di seduta molto impegnativa", C_ORANGE if pc >= 50 else C_GREEN), unsafe_allow_html=True)
        if fuori:
            nota(f"<strong>Attenzione:</strong> {', '.join(fuori)} fuori dal range delle tue sedute. "
                 "Il modello qui sta estrapolando: la stima è poco affidabile.", C_ORANGE)
        nota("L'intervallo mostra quanto sono d'accordo tra loro gli alberi, <strong>non</strong> un intervallo di confidenza statistico.", C_GREY)

    # =========================================================
    # TAB 5 — LIMITI
    # =========================================================
    with t5:
        sezione("Limiti da tenere a mente")
        st.markdown(f"""
        <div class='mlx-grid'>
            {card("N-of-1", "Un solo atleta: i risultati descrivono questo corridore, non si generalizzano.", C_CYAN)}
            {card(f"{len(tr)} + {len(te)}", "Sedute di training e di test: campione piccolo, stime instabili.", C_AMBER)}
            {card("Auto-valutati", "Sonno e stress sono riportati dall'atleta; il meteo è trascritto da Apple Weather.", C_BLUE)}
            {card("Nessuna causa", "Importanze e coefficienti descrivono associazioni nei dati, non effetti causali.", C_ORANGE)}
        </div>
        """, unsafe_allow_html=True)
        nota("Questa pagina non stima il rischio di infortunio: nel periodo di studio non ci sono infortuni registrati, "
             "quindi non esiste un'etichetta reale da cui imparare. È un supporto alla pianificazione e non sostituisce "
             "il parere di un allenatore o di un medico.", C_GREEN)

except Exception as e:
    st.error(f"Errore nel calcolo dei modelli: {e}")
