from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1] / "external" / "ml-bels"


def chunk_size_for(n):
    if n >= 30000:
        return 1000
    if n >= 15000:
        return 500
    if n >= 7000:
        return 250
    if n >= 1000:
        return 100
    if n > 250:
        return 50
    return 25


def run(X, Y, seed=0, **hp):
    import contextlib
    import io

    with contextlib.redirect_stdout(io.StringIO()):
        return _run(X, Y, seed, **hp)


def _run(X, Y, seed=0, N1=5, N2=5, N3=1, max_learners=3, tau=1.5):
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))
    import warnings

    from EBLS import EBLS
    from Module_missing_labels import Module_missing_labels
    from sklearn import preprocessing

    warnings.filterwarnings("ignore")
    np.random.seed(seed)
    random.seed(seed)

    data, labels = np.asarray(X, dtype=float), np.asarray(Y, dtype=float)
    n, L = labels.shape
    chunk_size = chunk_size_for(n)
    S = np.zeros((n, L), dtype=np.float32)
    R = np.zeros((n, L), dtype=np.float32)
    s, C = 0.8, 2 ** -30
    BLS = EBLS()
    full_labels_model = Module_missing_labels(L, N1, N2, N3, 2, chunk_size)
    models = [Module_missing_labels(2, N1, N2, N3, max_learners, chunk_size) for _ in range(L)]
    LC_now = 1000
    TT3 = []
    initialized = False

    for a in range(0, n, chunk_size):
        b = min(n, a + chunk_size)
        x_list, y_list = data[a:b], labels[a:b]
        m = len(y_list)
        new_y_list = np.concatenate((np.ones((L, m, 1)), np.zeros((L, m, 1))), axis=2)
        for k in range(m):
            rel = np.where(y_list[k] == 1)[0]
            new_y_list[rel, k, 0] = 0
            new_y_list[rel, k, 1] = 1
        missing_data = np.zeros((1, 0), dtype=int)
        missing_label = np.zeros((1, 0), dtype=int)
        new_y_list_mising = new_y_list.copy()
        y_list_missing_all = y_list.copy()

        if not initialized:
            beta_1 = np.array(BLS.BLS_online_init(True, x_list, s, C, N1, N2, N3))
            for kk in range(L):
                all_data_k = beta_1.reshape((beta_1.shape[0], -1))
                all_labeles_k = new_y_list[kk].reshape((-1, 2))
                models[kk].test_then_train(TT3, True, beta_1, new_y_list[kk], all_data_k, all_labeles_k,
                                           new_y_list_mising[kk], missing_data, missing_label, y_list_missing_all)
            full_labels_model.test_then_train(TT3, False, beta_1, y_list, beta_1, y_list,
                                              new_y_list_mising[L - 1], missing_data, missing_label,
                                              y_list_missing_all)
            initialized = True
        else:
            TT3 = BLS.test_first_phase(True, x_list)
            beta_1 = np.array(BLS.update_first_layer(True, x_list))
            preds_binary = []
            for kk in range(L):
                all_data_k = beta_1.reshape((beta_1.shape[0], -1))
                all_labeles_k = new_y_list[kk].reshape((-1, 2))
                m_pred, _ = models[kk].test_then_train(TT3, True, beta_1, new_y_list[kk], all_data_k,
                                                       all_labeles_k, new_y_list_mising[kk], missing_data,
                                                       missing_label, y_list_missing_all)
                preds_binary.append(m_pred)
            preds_binary = np.array(preds_binary, dtype=float)
            final_outcome, _ = full_labels_model.test_then_train(TT3, False, beta_1, y_list, beta_1, y_list,
                                                                 new_y_list_mising[L - 1], missing_data,
                                                                 missing_label, y_list_missing_all)
            final_outcome = np.array(final_outcome, dtype=float)
            if len(final_outcome) > 0:
                final_outcome = preprocessing.minmax_scale(final_outcome, feature_range=(0, 1), axis=1).T
            if len(final_outcome) > 0 and LC_now >= tau:
                preds_binary[:, :, 0] = np.abs(preds_binary[:, :, 0]) * (1 - final_outcome)
                preds_binary[:, :, 1] = np.abs(preds_binary[:, :, 1]) * final_outcome
            p0, p1 = preds_binary[:, :, 0].T, preds_binary[:, :, 1].T
            tot = p0 + p1
            score = np.where(tot > 0, p1 / np.where(tot > 0, tot, 1), 0.0)
            R[a:b] = score
            score = np.where(p1 > p0, np.maximum(score, 0.5 + 1e-6), np.minimum(score, 0.5 - 1e-6))
            none = ~(p1 > p0).any(1)
            if none.any():
                forced = p1[none].argmax(1)
                score[np.flatnonzero(none), forced] = 0.5
            S[a:b] = score
        LC_now = float((y_list == 1).sum(1).mean())
    return S, R
