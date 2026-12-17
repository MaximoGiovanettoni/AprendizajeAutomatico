"""Biblioteca del TP (Aprendizaje Automático, TA061).

Todo lo reutilizable vive acá: rutas, carga, limpieza, ingeniería de características,
preprocesadores, métricas, PSI y ensamble. El notebook y la maqueta MLOps importan de este módulo,
así el servicio usa exactamente las mismas transformaciones que el entrenamiento.
"""
import os, sys, time, json, hashlib, warnings, random
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# ---------------------------------------------------------------- rutas
_here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
if (_here.parent / "notebook").exists() or (_here.parent / "src").exists():
    ROOT = _here.parent          # tp/ (corrida local)
else:
    ROOT = Path.cwd()            # Colab u otro entorno
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
FIGS = ROOT / "figs"
MODELS = ROOT / "models"
CONC = ROOT / "conclusiones"
for _p in (RAW, PROC, FIGS, MODELS, CONC):
    _p.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- constantes del problema
TARGET = "fraud_bool"
TIME = "month"
CAT_COLS = ["payment_type", "employment_status", "housing_status", "source", "device_os"]
# columnas donde -1 significa "dato faltante" (lo dice el datasheet de BAF)
NEG1_COLS = ["prev_address_months_count", "current_address_months_count", "bank_months_count",
             "session_length_in_minutes", "device_distinct_emails_8w"]
SENSITIVE = ["customer_age", "income", "employment_status"]
# split temporal (el test no se toca hasta el Paso 8)
TRAIN_MONTHS = [0, 1, 2, 3, 4]
VAL_MONTHS = [5]
TEST_MONTHS = [6, 7]
SLA_TOTAL_MS = 100.0      # p95 del servicio completo (definido en el Paso 1)
SLA_TRANSFORM_MS = 20.0   # presupuesto para las transformaciones (trampa nº 3)


# ---------------------------------------------------------------- gráficos
def setup_plot():
    import matplotlib.pyplot as plt
    import seaborn as sns
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "axes.titleweight": "bold",
                         "axes.titlesize": 12, "axes.labelsize": 10})
    return plt


def savefig(name, fig=None):
    import matplotlib.pyplot as plt
    fig = fig or plt.gcf()
    fig.tight_layout()
    path = FIGS / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    print(f"[figura guardada] {path.relative_to(ROOT)}")
    return path


# ---------------------------------------------------------------- datos
def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def ensure_raw():
    """Descarga BAF desde Kaggle si no está (requiere KAGGLE_API_TOKEN). data/raw es inmutable."""
    csv = RAW / "Base.csv"
    if csv.exists():
        return csv
    import subprocess, zipfile
    env = os.environ.copy()
    if "KAGGLE_API_TOKEN" not in env and (ROOT / ".env").exists():
        for line in (ROOT / ".env").read_text().splitlines():
            if line.startswith("KAGGLE_API_TOKEN="):
                env["KAGGLE_API_TOKEN"] = line.split("=", 1)[1].strip()
    zdir = RAW / "baf_zip"
    zdir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["kaggle", "datasets", "download", "-d", "sgpjesus/bank-account-fraud-dataset-neurips-2022",
                    "-p", str(zdir)], check=True, env=env)
    with zipfile.ZipFile(next(zdir.glob("*.zip"))) as z:
        z.extract("Base.csv", RAW)
    return csv


def load_raw():
    return pd.read_csv(ensure_raw())


def split_masks(df):
    m = df[TIME]
    return (m.isin(TRAIN_MONTHS).values, m.isin(VAL_MONTHS).values, m.isin(TEST_MONTHS).values)


# ---------------------------------------------------------------- limpieza (paso 7: "modificar")
def clean(df):
    """Modifica los datos sin crear información nueva: centinelas -> NaN, tipos, constantes."""
    d = df.copy()
    for c in NEG1_COLS:
        d.loc[d[c] < 0, c] = np.nan
    d.loc[d["intended_balcon_amount"] < 0, "intended_balcon_amount"] = np.nan   # negativo = "no aplica"
    d.loc[d["velocity_6h"] < 0, "velocity_6h"] = np.nan                          # una velocidad no puede ser negativa
    d = d.drop(columns=[c for c in ["device_fraud_count"] if c in d.columns])   # constante = 0
    for c in CAT_COLS:
        d[c] = d[c].astype("category")
    return d


def outlier_flags(d, cols=None, k=3.0):
    """Marca (no descarta) outliers por IQR extendido (Tukey con k=3). Devuelve un DataFrame de flags."""
    cols = cols or ["velocity_6h", "velocity_24h", "velocity_4w", "zip_count_4w", "bank_branch_count_8w",
                    "days_since_request", "session_length_in_minutes", "intended_balcon_amount",
                    "credit_risk_score", "date_of_birth_distinct_emails_4w"]
    out = pd.DataFrame(index=d.index)
    for c in cols:
        q1, q3 = d[c].quantile([0.25, 0.75])
        iqr = q3 - q1
        out[f"out_{c}"] = ((d[c] < q1 - k * iqr) | (d[c] > q3 + k * iqr)).astype("int8")
    out["n_outliers"] = out.sum(axis=1).astype("int8")
    return out


# ---------------------------------------------------------------- ingeniería de características (paso 8: "transformar")
LEVELS = {
    "payment_type": ["AA", "AB", "AC", "AD", "AE"],
    "employment_status": ["CA", "CB", "CC", "CD", "CE", "CF", "CG"],
    "housing_status": ["BA", "BB", "BC", "BD", "BE", "BF", "BG"],
    "source": ["INTERNET", "TELEAPP"],
    "device_os": ["linux", "macintosh", "other", "windows", "x11"],
}


def make_features(d, use_age=True):
    """Recibe el DataFrame limpio. No usa `month` ni el target. Es vectorizado, sirve para 1 o N registros."""
    f = pd.DataFrame(index=d.index)
    num = ["income", "name_email_similarity", "prev_address_months_count", "current_address_months_count",
           "days_since_request", "intended_balcon_amount", "zip_count_4w", "velocity_6h", "velocity_24h",
           "velocity_4w", "bank_branch_count_8w", "date_of_birth_distinct_emails_4w", "credit_risk_score",
           "email_is_free", "phone_home_valid", "phone_mobile_valid", "bank_months_count", "has_other_cards",
           "proposed_credit_limit", "foreign_request", "session_length_in_minutes", "keep_alive_session",
           "device_distinct_emails_8w"]
    for c in num:
        f[c] = d[c].astype("float32")
    if use_age:
        f["customer_age"] = d["customer_age"].astype("float32")
    # banderas de faltante: en este dominio "no tener historial" es información
    f["prev_address_missing"] = d["prev_address_months_count"].isna().astype("int8")
    f["balcon_missing"] = d["intended_balcon_amount"].isna().astype("int8")
    f["bank_months_missing"] = d["bank_months_count"].isna().astype("int8")
    f["session_missing"] = d["session_length_in_minutes"].isna().astype("int8")
    # razones de velocidad (aceleración del comportamiento)
    f["vel_ratio_6h_24h"] = (d["velocity_6h"] / d["velocity_24h"]).clip(-1, 8).astype("float32")
    f["vel_ratio_24h_4w"] = (d["velocity_24h"] / d["velocity_4w"]).clip(0, 5).astype("float32")
    f["vel_ratio_6h_4w"] = (d["velocity_6h"] / d["velocity_4w"]).clip(-1, 8).astype("float32")
    f["credit_to_income"] = (d["proposed_credit_limit"] / d["income"]).clip(0, 25000).astype("float32")
    if use_age:
        f["addr_stability"] = (d["current_address_months_count"] / (d["customer_age"] * 12)).clip(0, 3).astype("float32")
    # transformaciones y binning
    f["days_request_log"] = np.log1p(d["days_since_request"].clip(lower=0)).astype("float32")
    f["session_bin"] = pd.cut(d["session_length_in_minutes"], [-np.inf, 1, 5, 15, np.inf], labels=False).astype("float32")
    # agregación de señales débiles de identidad/contacto
    f["weak_identity_flags"] = ((d["phone_home_valid"] == 0).astype(int) + (d["phone_mobile_valid"] == 0).astype(int)
                                + d["email_is_free"].astype(int) + d["foreign_request"].astype(int)
                                + (d["name_email_similarity"] < 0.1).astype(int)).astype("int8")
    for c in CAT_COLS:
        f[c] = pd.Categorical(d[c].astype(str), categories=LEVELS[c])
    return f


def split_cols(f):
    cats = [c for c in CAT_COLS if c in f.columns]
    nums = [c for c in f.columns if c not in cats]
    return nums, cats


def make_preprocessor(kind, f):
    """kind='tree' (ordinal + imputación -1) o 'linear' (mediana + escala + one-hot)."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
    nums, cats = split_cols(f)
    cat_levels = [LEVELS[c] for c in cats]
    if kind == "tree":
        num_p = SimpleImputer(strategy="constant", fill_value=-1)
        cat_p = OrdinalEncoder(categories=cat_levels, handle_unknown="use_encoded_value", unknown_value=-1)
    else:
        num_p = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
        cat_p = OneHotEncoder(categories=cat_levels, handle_unknown="ignore", sparse_output=False)
    ct = ColumnTransformer([("num", num_p, nums), ("cat", cat_p, cats)], verbose_feature_names_out=False)
    ct.set_output(transform="pandas")
    return ct


# ---------------------------------------------------------------- métricas
def tpr_at_fpr(y, s, fpr=0.01):
    """TPR cuando el umbral deja a lo sumo `fpr` de falsos positivos entre los legítimos."""
    from sklearn.metrics import roc_curve
    s = np.asarray(s)
    if s.ndim == 2:                      # PyCaret entrega predict_proba completo (n, 2)
        s = s[:, -1]
    f, t, _ = roc_curve(y, s)
    return float(np.interp(fpr, f, t))


def threshold_at_fpr(y, s, fpr=0.01):
    neg = np.sort(np.asarray(s)[np.asarray(y) == 0])
    return float(np.quantile(neg, 1 - fpr))


def eval_scores(y, s):
    from sklearn.metrics import roc_auc_score, average_precision_score
    return {"auc": roc_auc_score(y, s), "ap": average_precision_score(y, s),
            "tpr@1%fpr": tpr_at_fpr(y, s, 0.01), "tpr@5%fpr": tpr_at_fpr(y, s, 0.05)}


def psi(expected, actual, bins=10):
    """Population Stability Index con cortes por cuantiles del período de referencia."""
    e = pd.Series(expected).dropna()
    a = pd.Series(actual).dropna()
    if e.nunique() <= 1:
        return 0.0
    if e.nunique() <= bins:
        cats = sorted(e.unique())
        pe = np.array([(e == c).mean() for c in cats]) + 1e-6
        pa = np.array([(a == c).mean() for c in cats]) + 1e-6
    else:
        edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        pe = np.histogram(e, edges)[0] / len(e) + 1e-6
        pa = np.histogram(a, edges)[0] / len(a) + 1e-6
    return float(np.sum((pa - pe) * np.log(pa / pe)))


# ---------------------------------------------------------------- ensamble de 3 familias
class FittedModel:
    """Preprocesador + estimador + calibrador isotónico (se ajusta en validación)."""
    def __init__(self, name, family, prep, est):
        self.name, self.family, self.prep, self.est, self.iso = name, family, prep, est, None

    def raw_score(self, F):
        X = self.prep.transform(F)
        return self.est.predict_proba(X)[:, 1]

    def calibrate(self, F_val, y_val):
        from sklearn.isotonic import IsotonicRegression
        self.iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(self.raw_score(F_val), y_val)
        return self

    def score(self, F):
        s = self.raw_score(F)
        return self.iso.predict(s) if self.iso is not None else s


def ensemble_scores(models, F, weights=None):
    S = np.column_stack([m.score(F) for m in models])
    w = np.ones(len(models)) / len(models) if weights is None else np.asarray(weights) / np.sum(weights)
    return S, S @ w


def rank_spread(raw_scores_matrix, ref_matrix):
    """Desacuerdo: dispersión (max-min) de los percentiles de cada modelo respecto de una referencia (validación)."""
    P = np.column_stack([np.searchsorted(np.sort(ref_matrix[:, j]), raw_scores_matrix[:, j]) / len(ref_matrix)
                         for j in range(raw_scores_matrix.shape[1])])
    return P.max(axis=1) - P.min(axis=1)


def md_table(df, floatfmt=3):
    """DataFrame -> tabla markdown (para pegar en conclusiones)."""
    d = df.copy()
    cols = list(d.columns)
    out = ["| " + " | ".join(map(str, [d.index.name or ""] + cols)) + " |",
           "|" + "---|" * (len(cols) + 1)]
    for idx, r in d.iterrows():
        vals = [f"{v:.{floatfmt}f}" if isinstance(v, (float, np.floating)) else str(v) for v in r.values]
        out.append("| " + " | ".join([str(idx)] + vals) + " |")
    return "\n".join(out)


# ---------------------------------------------------------------- modelos de producción (3 familias) - reutilizable en Pasos 7, 8, 9 y 10
DEFAULT_PARAMS = {
    "lgbm": dict(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=100, subsample=0.8, subsample_freq=1,
                 colsample_bytree=0.8, reg_lambda=5.0),
    "logreg": dict(C=0.1, max_iter=500),
    "third": dict(kind="et", n_estimators=120, max_depth=14, min_samples_leaf=40, max_features=0.5),
}


def load_selected():
    return json.loads((PROC / "selected_features.json").read_text())


def load_params():
    p = PROC / "model_params.json"
    return json.loads(p.read_text()) if p.exists() else DEFAULT_PARAMS


def make_estimator(family, params, n_jobs=-1):
    if family == "lgbm":
        import lightgbm as lgb
        return lgb.LGBMClassifier(**{**params, "random_state": SEED, "n_jobs": n_jobs, "verbose": -1})
    if family == "logreg":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(**{**params, "random_state": SEED})
    if family == "third":
        p = dict(params)
        kind = p.pop("kind", "et")
        if kind == "et":
            from sklearn.ensemble import ExtraTreesClassifier
            return ExtraTreesClassifier(**p, random_state=SEED, n_jobs=n_jobs)
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(**p, random_state=SEED, n_jobs=n_jobs)
    raise ValueError(family)


FAMILY_LABEL = {"lgbm": "LightGBM (boosting de árboles)", "logreg": "Regresión logística (lineal)", "third": "Bosque aleatorio (bagging de árboles)"}
FAMILY_PREP = {"lgbm": "tree", "logreg": "linear", "third": "tree"}


def fit_family_models(F, y, train_mask, cols, params=None, n_jobs=-1, families=("lgbm", "logreg", "third")):
    params = params or load_params()
    out = []
    for fam in families:
        prep = make_preprocessor(FAMILY_PREP[fam], F[cols]).fit(F.loc[train_mask, cols])
        est = make_estimator(fam, params[fam], n_jobs=n_jobs).fit(prep.transform(F.loc[train_mask, cols]), y[train_mask])
        out.append(FittedModel(fam, FAMILY_LABEL[fam], prep, est))
    return out


class ColsModel:
    """Envuelve un FittedModel para fijar las columnas de entrada (así el servicio no necesita conocerlas)."""
    def __init__(self, fm, cols):
        self.fm, self.cols = fm, cols

    def score(self, F):
        return self.fm.score(F[self.cols])


# ---------------------------------------------------------------- scoring desde datos crudos (lo usa la evaluación, el QA de sesgos y la API)
RAW_COLUMNS = ["income", "name_email_similarity", "prev_address_months_count", "current_address_months_count", "customer_age",
               "days_since_request", "intended_balcon_amount", "payment_type", "zip_count_4w", "velocity_6h", "velocity_24h",
               "velocity_4w", "bank_branch_count_8w", "date_of_birth_distinct_emails_4w", "employment_status", "credit_risk_score",
               "email_is_free", "housing_status", "phone_home_valid", "phone_mobile_valid", "bank_months_count", "has_other_cards",
               "proposed_credit_limit", "foreign_request", "source", "session_length_in_minutes", "device_os", "keep_alive_session",
               "device_distinct_emails_8w"]


def raw_to_features(raw_df):
    """De solicitudes crudas (como llegan a la API) a características. Reutiliza clean() y make_features()."""
    r = raw_df.copy()
    r[TARGET] = 0
    r[TIME] = 0
    r["device_fraud_count"] = 0
    return make_features(clean(r))


def score_raw(bundle, raw_df):
    """Devuelve (matriz de scores por modelo, score ponderado) para solicitudes crudas."""
    F = raw_to_features(raw_df)[bundle["cols"]]
    S = np.column_stack([m.score(F) for m in bundle["models"]])
    return S, S @ (np.asarray(bundle["weights"]) / np.sum(bundle["weights"]))


def split_votes(S, thresholds):
    """Votos de los modelos: cuántos de los 3 marcan el registro con su propio umbral (FPR 1 % de cada uno). Devuelve (votos, hay_desacuerdo)."""
    v = (np.asarray(S) >= np.asarray(thresholds)).sum(axis=1)
    return v, (v > 0) & (v < np.asarray(S).shape[1])
