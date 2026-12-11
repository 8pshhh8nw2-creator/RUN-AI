"""Modelli della tesi RUNAI, in un solo posto.

Disegno (coerente con il Capitolo 4):
- solo variabili NOTE PRIMA della corsa come input (niente FC, RPE, velocita');
- split temporale: le ultime N_TEST sedute dello studio sono il test, il resto e' training;
- augmentation (jitter gaussiano multivariato) SOLO sul training;
- modelli "base" (solo carico) contro "contestuali" (carico + condizione + meteo + lavoro);
- confronto sempre con una baseline banale: un modello vale solo se la batte.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_TEST = 12          # ultime 12 sedute dello studio = test
SIGMA_REL = 0.03     # jitter fissato a priori, non scelto sul test
N_COPIE = 5          # copie "jitterate" per ogni seduta di training
SEED = 42

FEATURE_BASE = ["Distanza (km)", "Dislivello (m)", "Km 7gg"]
FEATURE_CONTESTO = FEATURE_BASE + ["Temp (°C)", "Vento (km/h)", "Ore Sonno", "Stress Lavoro", "Ore Lavoro"]
# Ore Lavoro e' quasi binaria (0 / 3.5): esclusa dal jitter
FEATURE_JITTER = ["Distanza (km)", "Dislivello (m)", "Km 7gg", "Temp (°C)", "Vento (km/h)", "Ore Sonno", "Stress Lavoro"]

ETICHETTE = {
    "Distanza (km)": "Km della seduta", "Dislivello (m)": "Dislivello", "Km 7gg": "Km nei 7 giorni prima",
    "Temp (°C)": "Temperatura", "Vento (km/h)": "Vento", "Ore Sonno": "Sonno",
    "Stress Lavoro": "Stress", "Ore Lavoro": "Ore di lavoro prima",
}


def split_temporale(df):
    studio = df[df["Set"] == "studio"].sort_values("Giorno").reset_index(drop=True)
    est = df[df["Set"] == "test esterno"].sort_values("Giorno").reset_index(drop=True)
    return studio.iloc[:-N_TEST].copy(), studio.iloc[-N_TEST:].copy(), est


def jitter(train, cols, target, sigma=SIGMA_REL, n=N_COPIE, seed=SEED):
    """Copie del training con rumore gaussiano relativo: x * (1 + N(0, sigma))."""
    rng = np.random.default_rng(seed)
    copie = [train[cols + [target]]]
    for _ in range(n):
        c = train[cols + [target]].copy()
        for f in FEATURE_JITTER:
            if f in cols:
                c[f] = c[f] * (1 + rng.normal(0, sigma, len(c)))
        copie.append(c)
    out = pd.concat(copie, ignore_index=True)
    for f in ("Distanza (km)", "Dislivello (m)", "Km 7gg", "Vento (km/h)", "Ore Sonno"):
        if f in out:
            out[f] = out[f].clip(lower=0)
    return out


def _mae(y, p):
    return float(mean_absolute_error(y, p)) if len(y) else float("nan")


def modello_passo(df):
    """Random Forest base vs contestuale per il passo (s/km)."""
    tr, te, ex = split_temporale(df)
    y = "Passo (s/km)"
    ris = {"n_train": len(tr), "n_test": len(te), "n_est": len(ex),
           "giorni_test": te["Giorno"].tolist(), "giorni_est": ex["Giorno"].tolist(),
           "reale_test": te[y].values, "reale_est": ex[y].values}
    baseline = float(tr[y].mean())
    ris["baseline"] = baseline
    ris["mae_baseline_test"] = _mae(te[y], np.full(len(te), baseline))
    ris["mae_baseline_est"] = _mae(ex[y], np.full(len(ex), baseline))
    for nome, cols in (("base", FEATURE_BASE), ("contestuale", FEATURE_CONTESTO)):
        aug = jitter(tr, cols, y)
        rf = RandomForestRegressor(n_estimators=400, min_samples_leaf=2, random_state=SEED, n_jobs=-1)
        rf.fit(aug[cols], aug[y])
        p_te = rf.predict(te[cols])
        p_ex = rf.predict(ex[cols]) if len(ex) else np.array([])
        ris[nome] = {
            "modello": rf, "cols": cols,
            "pred_test": p_te, "pred_est": p_ex,
            "mae_test": _mae(te[y], p_te), "mae_est": _mae(ex[y], p_ex),
            "importanze": pd.Series(rf.feature_importances_, index=cols).sort_values(ascending=False),
        }
    return ris


def modello_rpe(df, soglia=0.5):
    """Regressione logistica base vs contestuale per 'seduta molto impegnativa' (RPE >= 8)."""
    tr, te, ex = split_temporale(df)
    y = "RPE Alto"
    ris = {"n_train": len(tr), "n_test": len(te), "n_est": len(ex),
           "pos_train": int(tr[y].sum()), "pos_test": int(te[y].sum()), "pos_est": int(ex[y].sum()),
           "giorni_test": te["Giorno"].tolist(), "reale_test": te[y].values, "reale_est": ex[y].values,
           "rpe_test": te["RPE"].values}
    # baseline: dice sempre la classe piu' frequente nel training
    magg = int(tr[y].mean() >= 0.5)
    ris["baseline_classe"] = magg
    ris["acc_baseline_test"] = float((te[y] == magg).mean()) if len(te) else float("nan")
    for nome, cols in (("base", FEATURE_BASE), ("contestuale", FEATURE_CONTESTO)):
        lr = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))
        lr.fit(tr[cols], tr[y])
        pr_te = lr.predict_proba(te[cols])[:, 1]
        pr_ex = lr.predict_proba(ex[cols])[:, 1] if len(ex) else np.array([])
        pred = (pr_te >= soglia).astype(int)
        tn, fp, fn, tp = confusion_matrix(te[y], pred, labels=[0, 1]).ravel()
        coef = pd.Series(lr[-1].coef_[0], index=cols)
        ris[nome] = {
            "modello": lr, "cols": cols, "proba_test": pr_te, "proba_est": pr_ex,
            "vp": int(tp), "fp": int(fp), "vn": int(tn), "fn": int(fn),
            "acc_test": float((pred == te[y].values).mean()),
            "coef": coef.reindex(coef.abs().sort_values().index),
        }
    return ris


def simula(passo, rpe, valori):
    """Stima pre-seduta per uno scenario: passo con intervallo tra gli alberi + probabilita' RPE alto."""
    rf = passo["contestuale"]["modello"]
    X = pd.DataFrame([[valori[c] for c in FEATURE_CONTESTO]], columns=FEATURE_CONTESTO)
    alberi = np.array([t.predict(X.values)[0] for t in rf.estimators_])
    lr = rpe["contestuale"]["modello"]
    return {
        "passo": float(rf.predict(X)[0]),
        "passo_p10": float(np.percentile(alberi, 10)),
        "passo_p90": float(np.percentile(alberi, 90)),
        "p_rpe_alto": float(lr.predict_proba(X)[0, 1]) * 100,
    }


def fmt_passo(s):
    s = float(s)
    return f"{int(s // 60)}:{int(round(s % 60)):02d}"


# =====================================================================
# ANALISI AGGIUNTIVE (per la pagina)
# =====================================================================
def _rf(n=200):
    return RandomForestRegressor(n_estimators=n, min_samples_leaf=2, random_state=SEED, n_jobs=-1)


def _fit_passo(train, cols, n=200):
    aug = jitter(train, cols, "Passo (s/km)")
    m = _rf(n)
    m.fit(aug[cols], aug["Passo (s/km)"])
    return m


def walk_forward_passo(df, inizio=30):
    """Origine mobile: per ogni seduta t >= inizio, addestra su 0..t-1 e prevede t."""
    studio = df[df["Set"] == "studio"].sort_values("Giorno").reset_index(drop=True)
    righe = []
    for t in range(inizio, len(studio)):
        tr = studio.iloc[:t]
        x = studio.iloc[[t]]
        mb = _fit_passo(tr, FEATURE_BASE)
        mc = _fit_passo(tr, FEATURE_CONTESTO)
        righe.append({"Giorno": x["Giorno"].iloc[0], "Reale": float(x["Passo (s/km)"].iloc[0]),
                      "Banale": float(tr["Passo (s/km)"].mean()),
                      "Base": float(mb.predict(x[FEATURE_BASE])[0]),
                      "Contestuale": float(mc.predict(x[FEATURE_CONTESTO])[0])})
    out = pd.DataFrame(righe)
    for c in ("Banale", "Base", "Contestuale"):
        out[f"Err {c}"] = (out[c] - out["Reale"]).abs()
        out[f"MAE cum {c}"] = out[f"Err {c}"].expanding().mean()
    return out


def walk_forward_rpe(df, inizio=30):
    studio = df[df["Set"] == "studio"].sort_values("Giorno").reset_index(drop=True)
    righe = []
    for t in range(inizio, len(studio)):
        tr = studio.iloc[:t]
        x = studio.iloc[[t]]
        r = {"Giorno": x["Giorno"].iloc[0], "Reale": int(x["RPE Alto"].iloc[0]), "RPE": float(x["RPE"].iloc[0]),
             "Banale": float(tr["RPE Alto"].mean())}
        for nome, cols in (("Base", FEATURE_BASE), ("Contestuale", FEATURE_CONTESTO)):
            if tr["RPE Alto"].nunique() < 2:
                r[nome] = r["Banale"]
                continue
            lr = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))
            lr.fit(tr[cols], tr["RPE Alto"])
            r[nome] = float(lr.predict_proba(x[cols])[0, 1])
        righe.append(r)
    return pd.DataFrame(righe)


def auc_semplice(y, p):
    """AUC = probabilita' che un caso positivo abbia punteggio piu' alto di uno negativo."""
    y, p = np.asarray(y), np.asarray(p)
    pos, neg = p[y == 1], p[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(np.mean([(a > b) + 0.5 * (a == b) for a in pos for b in neg]))


def roc_punti(y, p):
    y, p = np.asarray(y), np.asarray(p)
    soglie = np.r_[np.inf, np.sort(np.unique(p))[::-1], -np.inf]
    P, N = max((y == 1).sum(), 1), max((y == 0).sum(), 1)
    fpr = [((p >= s) & (y == 0)).sum() / N for s in soglie]
    tpr = [((p >= s) & (y == 1)).sum() / P for s in soglie]
    return np.array(fpr), np.array(tpr)


def bootstrap_diff(err_a, err_b, n=4000, seed=SEED):
    """IC 95% della differenza di errore medio (a - b) ricampionando le sedute."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(err_a), np.asarray(err_b)
    idx = rng.integers(0, len(a), (n, len(a)))
    d = a[idx].mean(1) - b[idx].mean(1)
    return float(np.mean(a - b)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float((d < 0).mean())


def learning_curve_passo(df, taglie=(10, 15, 20, 25, 30, 35, 40)):
    """Errore sul test usando solo le ultime n sedute di training: piu' dati aiutano?"""
    tr, te, _ = split_temporale(df)
    righe = []
    for n in taglie:
        if n > len(tr):
            continue
        sub = tr.iloc[-n:]
        r = {"n": n, "Banale": _mae(te["Passo (s/km)"], np.full(len(te), sub["Passo (s/km)"].mean()))}
        for nome, cols in (("Base", FEATURE_BASE), ("Contestuale", FEATURE_CONTESTO)):
            m = _fit_passo(sub, cols)
            r[nome] = _mae(te["Passo (s/km)"], m.predict(te[cols]))
        righe.append(r)
    return pd.DataFrame(righe)


def dipendenza_parziale(modello, cols, riferimento, feature, n=25):
    """Come cambia la previsione muovendo UNA variabile, con le altre ai valori di riferimento."""
    lo, hi = riferimento[feature].quantile(0.05), riferimento[feature].quantile(0.95)
    griglia = np.linspace(lo, hi, n)
    base = riferimento[cols].median()
    X = pd.DataFrame([base.values] * n, columns=cols)
    X[feature] = griglia
    return griglia, modello.predict(X)


def sensibilita(modello, cols, scenario, scala):
    """Effetto sul passo di +/- 1 deviazione standard di ciascuna variabile, partendo dallo scenario."""
    x0 = pd.DataFrame([[scenario[c] for c in cols]], columns=cols)
    p0 = float(modello.predict(x0)[0])
    righe = []
    for c in cols:
        lo, hi = x0.copy(), x0.copy()
        lo[c] = max(0.0, lo[c].iloc[0] - scala[c])
        hi[c] = hi[c].iloc[0] + scala[c]
        righe.append({"Variabile": c, "meno": float(modello.predict(lo)[0]) - p0, "piu": float(modello.predict(hi)[0]) - p0})
    out = pd.DataFrame(righe)
    out["ampiezza"] = (out["piu"] - out["meno"]).abs()
    return p0, out.sort_values("ampiezza")
