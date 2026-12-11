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
