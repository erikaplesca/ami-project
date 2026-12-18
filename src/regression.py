"""
Rețeta noastră: brain score pe Pereira2018 ca în reproduce.py, dar schimbăm, pe rând, două
lucruri și lăsăm restul neschimbat (trăsăturile, Pearson, agregarea, plafonul):

  --regressor ols    LinearRegression, ca în neural-nlp
  --regressor ridge  StandardScaler + RidgeCV(alphas=logspace(-1, 5, 13), alpha_per_target=True),
                     ca fit_voxelwise() din voxel_semantics.py: câte un alpha pentru fiecare voxel,
                     ales doar pe propozițiile de antrenare (leave-one-out eficient)
  --split sentence   KFold(5, shuffle=True, random_state=1) pe propoziții, ca în neural-nlp
  --split passage    GroupKFold(5) pe pasaje (experiment + passage_index): toate propozițiile
                     unui pasaj ajung în același fold, deci la antrenare modelul nu vede
                     niciodată alte propoziții din pasajul pe care îl testăm

Verificarea: --regressor ols --split sentence trebuie să dea exact rezultatul din
reproduce.py (aceleași fold-uri, aceeași regresie).

Rulare:
  python src/regression.py --features data/features/gpt2_topic.npz --all
  python src/regression.py --features data/features/gpt2_topic.npz --regressor ridge --split passage

Scrie:
  results/ours/<model>_<regressor>_<split>.csv   aceleași coloane ca în results/reproduction/,
                                                 plus coloana `split`
  results/ours/voxels/<model>_<regressor>_<split>.npz   r pe fiecare voxel și fiecare strat
                                                 (pentru FDR și pentru scorul pe zone)
  results/ours/timing.csv                        cât durează fiecare combinație
"""
import argparse
import platform
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import load_features
from reproduce import aggregate, load_brain, load_ceiling
from voxel_semantics import ALPHAS, pearson_cols

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results" / "ours"
REGRESSORS = ("ols", "ridge")
SPLITS = ("sentence", "passage")


def make_regressor(name: str):
    """Regresia de la trăsăturile unui strat la toți voxelii (câte un model pentru fiecare voxel)."""
    if name == "ols":
        return LinearRegression()
    return make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS, alpha_per_target=True))


def make_folds(n_rows: int, groups: np.ndarray, split: str, seed: int = 1):
    """Cele 5 perechi (antrenare, test), pe propoziții amestecate sau pe pasaje întregi."""
    idx = np.arange(n_rows)
    if split == "sentence":
        return KFold(5, shuffle=True, random_state=seed).split(idx)
    return GroupKFold(5).split(idx, groups=groups)


def raw_voxel_scores(X: np.ndarray, Y: np.ndarray, experiment: np.ndarray,
                     passage: np.ndarray, regressor: str, split: str) -> np.ndarray:
    """r pe fiecare voxel, mediat pe fold-uri și pe experimente; NaN unde voxelul nu are date.

    Face același lucru ca raw_voxel_scores() din reproduce.py; diferă doar regresia
    (make_regressor) și felul în care se fac fold-urile (make_folds).
    """
    per_exp = []
    for e in np.unique(experiment):
        rows = np.where(experiment == e)[0]
        Xe, Ye = X[rows], Y[rows]
        vox = ~np.isnan(Ye).any(0)            # voxelii participanților care au făcut experimentul
        r_folds = []
        for tr, te in make_folds(len(rows), passage[rows], split):
            reg = make_regressor(regressor).fit(Xe[tr], Ye[tr][:, vox])
            r_folds.append(pearson_cols(reg.predict(Xe[te]), Ye[te][:, vox]))
        r = np.full(Y.shape[1], np.nan)
        r[vox] = np.mean(r_folds, 0)
        per_exp.append(r)
    with warnings.catch_warnings():  # voxelii fără date în niciun experiment rămân NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(per_exp, 0)


def score_model(features_path: str, regressor: str, split: str, brain: tuple,
                ceiling: float, layers: list | None = None) -> list:
    """Brain score pe fiecare strat, pentru o combinație (regresie, împărțire); scrie rezultatele."""
    model = Path(features_path).stem.rsplit("_", 1)[0]
    sid, all_layers, X = load_features(features_path)
    Y, stim, neur = brain
    assert (sid == stim["stimulus_id"].to_numpy().astype(str)).all(), "ordinea propozitiilor difera"
    subjects = neur["subject"].to_numpy().astype(str)
    experiment = stim["experiment"].to_numpy().astype(str)
    passage = (stim["experiment"].astype(str) + "." + stim["passage_index"].astype(str)).to_numpy()

    print(f"\n=== {model} | {regressor} | split pe {split} ===")
    start = time.perf_counter()
    rows, summary, r_layers = [], [], {}
    for layer in layers or all_layers:
        r_vox = raw_voxel_scores(X[layer], Y, experiment, passage, regressor, split)
        score, err, subj_median = aggregate(r_vox, subjects, ceiling)
        summary.append((layer, score, err))
        r_layers[layer] = r_vox.astype(np.float32)
        print(f"  {layer:28s} brain score = {score:.3f} +/- {err:.3f}")
        for s, m in subj_median.items():
            rows.append((s, model, regressor, split, layer, "all", "median_r", m))
            rows.append((s, model, regressor, split, layer, "all", "brain_score", m / ceiling))
    seconds = time.perf_counter() - start

    name = f"{model}_{regressor}_{split}"
    (OUT_DIR / "voxels").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["participant", "model", "regressor", "split", "layer", "roi",
                                "metric", "value"]).to_csv(OUT_DIR / f"{name}.csv", index=False)
    np.savez_compressed(OUT_DIR / "voxels" / f"{name}.npz",
                        layers=np.array(list(r_layers)), r=np.stack(list(r_layers.values())),
                        subject=subjects, roi=neur["roi"].to_numpy().astype(str))
    log_time(model, regressor, split, len(r_layers), seconds)

    best = max(summary, key=lambda t: t[1])
    print(f"Cel mai bun strat: {best[0]} = {best[1]:.3f} +/- {best[2]:.3f}  ({seconds:.0f} s)")
    return summary


def log_time(model: str, regressor: str, split: str, n_layers: int, seconds: float) -> None:
    """Adaugă timpul de rulare în results/ours/timing.csv (raportul cere această informație)."""
    path = OUT_DIR / "timing.csv"
    row = pd.DataFrame([dict(model=model, regressor=regressor, split=split, n_layers=n_layers,
                             seconds=round(seconds, 1), machine=platform.platform())])
    old = pd.read_csv(path) if path.exists() else None
    if old is not None:  # o rulare nouă a aceleiași combinații înlocuiește rândul vechi
        same = (old.model == model) & (old.regressor == regressor) & (old.split == split)
        row = pd.concat([old[~same], row], ignore_index=True)
    row.to_csv(path, index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True, help="fisier .npz din src/features.py")
    ap.add_argument("--regressor", choices=REGRESSORS, default="ols")
    ap.add_argument("--split", choices=SPLITS, default="sentence")
    ap.add_argument("--all", action="store_true", help="toate cele 4 combinatii (designul 2 x 2)")
    ap.add_argument("--layers", nargs="*", help="doar aceste straturi (implicit toate)")
    args = ap.parse_args()

    brain, ceiling = load_brain(), load_ceiling()   # o singură dată, pentru toate combinațiile
    combos = [(r, s) for r in REGRESSORS for s in SPLITS] if args.all else [(args.regressor, args.split)]
    for regressor, split in combos:
        score_model(args.features, regressor, split, brain, ceiling, args.layers)
