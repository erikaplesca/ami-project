"""
Aceeași regresie Ridge ca în regression.py (StandardScaler + RidgeCV cu alpha ales per voxel
prin leave-one-out), dar calculată mult mai repede când Y se schimbă și X rămâne fix, cum se
întâmplă la testul de permutare (sute de rulări cu aceleași trăsături și aceleași fold-uri).

De ce e echivalentă: RidgeCV(alpha_per_target=True) alege alpha-ul cu cea mai mică eroare
leave-one-out și apoi face predicția cu acel alpha. Pentru Ridge cu intercept eroarea LOO are
forma închisă: e_i = c_i / d_i, cu c = G y_c, G = (K + alpha I)^-1, K = X_c X_c^T (X centrat),
d_i = G_ii - (G 1)_i^2 / (1^T G 1)  (formula din sklearn._ridge._RidgeGCV, varianta "eigen gram").
Descompunerea K = Q diag(lambda) Q^T depinde doar de X și de fold, deci o facem O SINGURĂ DATĂ
pentru fiecare fold; pentru fiecare Y nou rămân doar înmulțiri de matrice.

Verificare: python src/fast_ridge.py (compară cu raw_voxel_scores din regression.py pe un strat).
"""
import warnings

import numpy as np
from sklearn.model_selection import GroupKFold, KFold

from voxel_semantics import ALPHAS, pearson_cols


class FoldCache:
    """Tot ce depinde doar de trăsături, pentru un fold: standardizare, descompunerea nucleului."""

    def __init__(self, Xtr: np.ndarray, Xte: np.ndarray, tr: np.ndarray, te: np.ndarray):
        self.tr, self.te = tr, te
        mu, sd = Xtr.mean(0), Xtr.std(0)
        sd[sd == 0] = 1.0                                   # ca StandardScaler
        A = (Xtr - mu) / sd
        B = (Xte - mu) / sd
        A -= A.mean(0)                                      # deja ~0; pentru siguranță numerică
        n = len(A)
        K = A @ A.T
        lam, Q = np.linalg.eigh(K)
        lam = np.clip(lam, 0, None)
        self.Q = Q.astype(np.float32)
        self.Kte = (B @ A.T).astype(np.float32)            # (n_test, n_train)
        q1 = Q.T @ np.ones(n)
        self.D = [1.0 / (lam + a) for a in ALPHAS]          # per alpha: 1/(lambda + alpha)
        self.d = []                                         # per alpha: d_i din formula LOO
        for D in self.D:
            G_diag = (Q ** 2) @ D
            G1 = Q @ (D * q1)
            self.d.append((G_diag - G1 ** 2 / G1.sum()).astype(np.float32))
        self.n = n

    def predict(self, Ytr: np.ndarray) -> np.ndarray:
        """Predicția pe fold-ul de test pentru toți voxelii; alpha ales per voxel prin LOO."""
        ymean = Ytr.mean(0)
        Yc = (Ytr - ymean).astype(np.float32)
        Yt = self.Q.T @ Yc                                  # (n, T)
        T = Yc.shape[1]
        best_sse = np.full(T, np.inf, np.float32)
        best_c = np.zeros_like(Yc)
        for D, d in zip(self.D, self.d):
            c = self.Q @ (D.astype(np.float32)[:, None] * Yt)
            sse = ((c / d[:, None]) ** 2).sum(0)
            better = sse < best_sse                         # la egalitate rămâne primul alpha, ca RidgeCV
            best_sse = np.where(better, sse, best_sse)
            best_c[:, better] = c[:, better]
        return self.Kte @ best_c + ymean.astype(np.float32)


class PassageRidge:
    """Brain score per voxel (ca raw_voxel_scores din regression.py, regresie Ridge), rapid pentru
    mai multe Y cu aceleași trăsături X și aceleași fold-uri."""

    def __init__(self, X, experiment, passage, split="passage", seed=1):
        self.experiment = experiment
        self.folds = {}
        for e in np.unique(experiment):
            rows = np.where(experiment == e)[0]
            idx = np.arange(len(rows))
            if split == "sentence":
                pairs = KFold(5, shuffle=True, random_state=seed).split(idx)
            else:
                pairs = GroupKFold(5).split(idx, groups=passage[rows])
            self.folds[e] = (rows, [FoldCache(X[rows][tr], X[rows][te], tr, te) for tr, te in pairs])

    def scores(self, Y: np.ndarray) -> np.ndarray:
        per_exp = []
        for e, (rows, folds) in self.folds.items():
            Ye = Y[rows]
            vox = ~np.isnan(Ye).any(0)
            Yv = Ye[:, vox]
            r_folds = []
            for f in folds:
                pred = f.predict(Yv[f.tr])
                r_folds.append(pearson_cols(pred.astype(np.float64), Yv[f.te]))
            r = np.full(Y.shape[1], np.nan)
            r[vox] = np.mean(r_folds, 0)
            per_exp.append(r)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmean(per_exp, 0)


if __name__ == "__main__":   # verificare față de implementarea cu sklearn din regression.py
    import time
    from features import FEATURES_DIR, load_features
    from regression import raw_voxel_scores
    from reproduce import load_brain

    Y, stim, _ = load_brain()
    experiment = stim["experiment"].astype(str).to_numpy()
    passage = (stim["experiment"].astype(str) + "." + stim["passage_index"].astype(str)).to_numpy()
    for model, layer in [("gpt2", "encoder.h.11"), ("control", "length+position")]:
        _, _, X = load_features(FEATURES_DIR / f"{model}_topic.npz")
        for split in ["passage", "sentence"]:
            t = time.perf_counter(); ref = raw_voxel_scores(X[layer], Y, experiment, passage, "ridge", split)
            t_ref = time.perf_counter() - t
            t = time.perf_counter(); pr = PassageRidge(X[layer], experiment, passage, split)
            t_init = time.perf_counter() - t
            t = time.perf_counter(); fast = pr.scores(Y); t_fast = time.perf_counter() - t
            ok = ~np.isnan(ref)
            print(f"{model} {split}: max|diff| = {np.abs(ref[ok] - fast[ok]).max():.2e}, "
                  f"corr = {np.corrcoef(ref[ok], fast[ok])[0, 1]:.6f}, NaN la fel: {(np.isnan(ref) == np.isnan(fast)).all()} | "
                  f"sklearn {t_ref:.1f} s, rapid {t_fast:.1f} s (+{t_init:.1f} s o singura data)")
