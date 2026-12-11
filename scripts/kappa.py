"""
(C) 2023-2026 ErasmusMC, Rotterdam, the Netherlands
Erik M. van Mulligen
"""
import numpy as np
from sklearn.metrics import cohen_kappa_score
from src.Comparison.comparison import Comparison

WEIGHTS = [None, 'linear', 'quadratic']


def count_unique(items):
    return len(set(items))


def compute_kappa(y_true, y_pred, weights: str = None):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    labels = np.union1d(y_true, y_pred)
    rng = np.random.default_rng(42)
    n_boot = 10_000
    n = len(y_true)

    k = cohen_kappa_score(y_true, y_pred, weights=weights, labels=labels)

    estimates = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt, yp = y_true[idx], y_pred[idx]
        # skip degenerate resamples where kappa is undefined
        if len(np.union1d(yt, yp)) < 2:
            continue
        est = cohen_kappa_score(yt, yp, weights=weights, labels=labels)
        if np.isfinite(est):
            estimates.append(est)

    if len(estimates) > 0:
        lower, upper = np.percentile(estimates, [2.5, 97.5])
    else:
        lower, upper = np.nan, np.nan

    return k, lower, upper


def get_emotions(filename: str, emotion: str = None):
    human_annotations = Comparison().open(filename=filename)
    annotators = [a for a in human_annotations['breast cancer'].keys() if a != 'gold']

    y_true = []
    y_pred = []
    for a, annotator in enumerate(annotators):
        for cancer in Comparison().CANCERS:
            for aid in human_annotations[cancer][annotator]:
                if emotion is None:
                    for e in Comparison().EMOTIONS:
                        y_pred.append(human_annotations[cancer][annotator][aid][e])
                        y_true.append(human_annotations[cancer]['gold'][aid][e])
                else:
                    y_pred.append(human_annotations[cancer][annotator][aid][emotion])
                    y_true.append(human_annotations[cancer]['gold'][aid][emotion])

    return y_true, y_pred


def get_stages(filename: str):
    human_annotations = Comparison().open(filename=filename)
    annotators = [a for a in human_annotations['breast cancer'].keys() if a != 'gold']

    y_true = []
    y_pred = []
    for a, annotator in enumerate(annotators):
        for cancer in Comparison().CANCERS:
            for aid in human_annotations[cancer][annotator]:
                for s, stage in enumerate(Comparison().STAGES):
                    if human_annotations[cancer][annotator][aid][stage]:
                        y_pred.append(s)
                    if human_annotations[cancer]['gold'][aid][stage]:
                        y_true.append(s)

    return y_true, y_pred


if __name__ == "__main__":
    filename = 'data/human.xlsx'
    y_true, y_pred = get_emotions(filename)

    for weight in WEIGHTS:
        k, lower, upper = compute_kappa(y_true, y_pred, weights=weight)
        print(f"emotions overall kappa {weight} = {k:.3f}, 95% bootstrap CI: [{lower:.3f}, {upper:.3f}]")

    for emotion in Comparison().EMOTIONS:
        print(f'\nemotion: {emotion}')
        y_true, y_pred = get_emotions(filename, emotion=emotion)
        for weight in WEIGHTS:
            k, lower, upper = compute_kappa(y_true, y_pred, weights=weight)
            print(f"\tkappa {weight}: {k:.5f}, 95% bootstrap CI: [{lower:.5f}, {upper:.5f}]")

    y_true, y_pred = get_stages(filename)
    for weight in WEIGHTS:
        k, lower, upper = compute_kappa(y_true, y_pred, weights=weight)
        print(f"stages overall {weight} kappa = {k:.3f}, 95% bootstrap CI: [{lower:.3f}, {upper:.3f}]")
