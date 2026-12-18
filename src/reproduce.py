"""
Brain score pe Pereira2018, după rețeta exactă din neural-nlp (Schrimpf et al. 2021):
neural_nlp/benchmarks/neural.py, clasa PereiraEncoding (commit 6e1a989).

Rețeta:
  1. Fiecare experiment (384sentences, 243sentences) e notat separat. Din fiecare se scot
     voxelii cu valori lipsă (`cross_assembly.dropna('neuroid')`).
  2. Validare încrucișată: KFold(5, shuffle=True, random_state=1) pe PROPOZIȚII
     (split_coord='stimulus_id', stratification_coord=None), ca în brain-score.
  3. Regresie OLS (LinearRegression din sklearn) de la trăsăturile unui strat la toți voxelii.
  4. r Pearson pentru fiecare voxel, pe propozițiile de test; media pe fold-uri, apoi pe experimente.
  5. Mediana pe voxelii fiecărui participant, apoi mediana pe participanți.
  6. Împărțirea la plafonul de zgomot calculat dinainte (Pereira2018-encoding-ceiling, 0.3186).
     Eroarea = MAD (scalat normal, ca vechiul scipy.stats.median_absolute_deviation) / plafon.

Rulare:
  python src/reproduce.py --features data/features/gpt2_topic.npz
Scrie results/reproduction/<model>.csv în formatul stabilit (participant, model, regressor,
layer, roi, metric, value) și afișează scorul pe fiecare strat, iar la final scorul publicat
de neural-nlp (precomputed-scores.csv), ca să le putem compara.
"""
import argparse
import hashlib
import urllib.request
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import median_abs_deviation
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold

from features import load_features
from voxel_semantics import download_pereira, pearson_cols

ROOT = Path(__file__).resolve().parent.parent
CEILING_URL = "https://brainio-language.s3.amazonaws.com/Pereira2018-encoding-ceiling.nc"
CEILING_SHA1 = "ef10b41b4d0dffcbe22144e75add3610a9faf04d"
CEILING_PATH = ROOT / "data" / "raw" / "Pereira2018-encoding-ceiling.nc"
OUT_DIR = ROOT / "results" / "reproduction"

# Scorurile din neural-nlp/precomputed-scores.csv (benchmark-ul Pereira2018-encoding),
# la cel mai bun strat, ca să avem cu ce compara: (strat, scor, eroare).
PRECOMPUTED = {
    "gpt2": ("encoder.h.11", 0.826, 0.168),
    "gpt2-untrained": ("encoder.h.5", 0.535, 0.047),
    "bert-base-uncased": ("encoder.layer.11.output", 0.571, 0.072),
    "bert-base-uncased-untrained": ("encoder.layer.11.output", 0.165, 0.101),
    "glove": ("projection", 0.129, 0.054),
}


def load_ceiling():
    """Plafonul de zgomot din neural-nlp (valoarea centrală)."""
    import xarray as xr
    if not CEILING_PATH.exists():
        CEILING_PATH.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(CEILING_URL, CEILING_PATH)
    if hashlib.sha1(CEILING_PATH.read_bytes()).hexdigest() != CEILING_SHA1:
        raise ValueError(f"SHA1 gresit pentru {CEILING_PATH}")
    return float(xr.open_dataarray(CEILING_PATH).values[0])


def load_brain():
    """Matricea 627 x 13.553, cu propozițiile în ordinea de citire, plus datele despre voxeli."""
    from brainscore_core.supported_data_standards.brainio.assemblies import (
        AssemblyLoader, NeuroidAssembly)
    a = AssemblyLoader(cls=NeuroidAssembly, file_path=str(download_pereira())).load()
    stim = a.indexes["presentation"].to_frame(index=False)
    order = stim.sort_values(["experiment", "stimulus_num"]).index.to_numpy()
    stim = stim.loc[order].reset_index(drop=True)
    neur = a.indexes["neuroid"].to_frame(index=False)
    return a.values[order].astype(float), stim, neur


def raw_voxel_scores(X, Y, experiment, seed=1):
    """r pentru fiecare voxel, mediat pe fold-uri și pe experimente; NaN unde lipsesc date."""
    per_exp = []
    for e in np.unique(experiment):
        rows = np.where(experiment == e)[0]
        Ye = Y[rows]
        vox = ~np.isnan(Ye).any(0)
        r_folds = []
        for tr, te in KFold(5, shuffle=True, random_state=seed).split(rows):
            reg = LinearRegression().fit(X[rows][tr], Ye[tr][:, vox])
            r_folds.append(pearson_cols(reg.predict(X[rows][te]), Ye[te][:, vox]))
        r = np.full(Y.shape[1], np.nan)
        r[vox] = np.mean(r_folds, 0)
        per_exp.append(r)
    with warnings.catch_warnings():  # voxelii fără date în niciun experiment rămân NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(per_exp, 0)


def aggregate(r_vox, subjects, ceiling):
    """Mediana pe voxelii fiecărui participant, apoi mediana pe participanți, împărțită la plafon."""
    subj_ids = sorted(set(subjects))
    subj_median = np.array([np.nanmedian(r_vox[subjects == s]) for s in subj_ids])
    center = np.median(subj_median)
    error = median_abs_deviation(np.nan_to_num(subj_median), scale="normal")
    return center / ceiling, error / ceiling, dict(zip(subj_ids, subj_median))


def score_model(features_path, layers=None):
    model = Path(features_path).stem.rsplit("_", 1)[0]
    sid, all_layers, X = load_features(features_path)
    Y, stim, neur = load_brain()
    assert (sid == stim["stimulus_id"].to_numpy().astype(str)).all(), "ordinea propozitiilor difera"
    ceiling = load_ceiling()
    subjects = neur["subject"].to_numpy().astype(str)
    experiment = stim["experiment"].to_numpy().astype(str)

    rows, summary = [], []
    for layer in layers or all_layers:
        r_vox = raw_voxel_scores(X[layer], Y, experiment)
        score, err, subj_median = aggregate(r_vox, subjects, ceiling)
        summary.append((layer, score, err))
        print(f"  {layer:28s} brain score = {score:.3f} +/- {err:.3f}")
        for s, m in subj_median.items():
            rows.append((s, model, "ols", layer, "all", "median_r", m))
            rows.append((s, model, "ols", layer, "all", "brain_score", m / ceiling))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{Path(features_path).stem}.csv"
    pd.DataFrame(rows, columns=["participant", "model", "regressor", "layer", "roi", "metric",
                                "value"]).to_csv(out, index=False)
    best = max(summary, key=lambda t: t[1])
    print(f"Cel mai bun strat: {best[0]} = {best[1]:.3f} +/- {best[2]:.3f} (plafon {ceiling:.4f})")
    if model in PRECOMPUTED:
        l, s, e = PRECOMPUTED[model]
        print(f"neural-nlp precalculat: {l} = {s:.3f} +/- {e:.3f}")
    print(f"Scris {out}")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True, help="fisier .npz din src/features.py")
    ap.add_argument("--layers", nargs="*", help="doar aceste straturi (implicit toate)")
    args = ap.parse_args()
    score_model(args.features, args.layers)
