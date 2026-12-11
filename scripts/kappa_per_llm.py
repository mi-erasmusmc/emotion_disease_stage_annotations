"""
(C) 2023-2026 ErasmusMC, Rotterdam, the Netherlands
Erik M. van Mulligen
"""
import numpy as np
from sklearn.metrics import cohen_kappa_score
from src.Comparison.comparison import Comparison
import warnings

warnings.filterwarnings("ignore")
WEIGHTS = [None, 'linear']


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


def get_emotions(llm_annotations, human_annotations, emotion: str = None):
    y_true = []
    y_pred = []
    for cancer in Comparison().CANCERS:
        for aid in human_annotations[cancer]['gold']:
            if emotion is None:
                for e in Comparison().EMOTIONS:
                    y_pred.append(llm_annotations[cancer]['gold'][aid][e])
                    y_true.append(human_annotations[cancer]['gold'][aid][e])
            else:
                y_pred.append(llm_annotations[cancer]['gold'][aid][emotion])
                y_true.append(human_annotations[cancer]['gold'][aid][emotion])

    return y_true, y_pred


def get_stages(llm_annotations, human_annotations):
    y_true = []
    y_pred = []
    for cancer in Comparison().CANCERS:
        for aid in human_annotations[cancer]['gold']:
            for s, stage in enumerate(Comparison().STAGES):
                if llm_annotations[cancer]['gold'][aid][stage]:
                    y_pred.append(s)
                if human_annotations[cancer]['gold'][aid][stage]:
                    y_true.append(s)

    return y_true, y_pred


if __name__ == "__main__":
    llm_filenames = {
        'gpt-5.2-medium': 'data/gpt5.2-medium.xlsx',
        'gpt-oss-20b': 'data/gpt-oss-20b.xlsx',
        'mistral-3.2-24B': 'data/mistral-small-3.2.xlsx'
    }
    human_filename = "data/human.xlsx"
    human_annotations = Comparison().open(filename=human_filename)

    for llm in llm_filenames:
        llm_filename = llm_filenames[llm]
        llm_annotations = Comparison().open(filename=llm_filename)

        y_true, y_pred = get_emotions(llm_annotations, human_annotations)
        labels = np.union1d(y_true, y_pred)

        print(f'\noverall emotions:')
        for weight in WEIGHTS:
            k, lower, upper = compute_kappa(y_true, y_pred, weights=weight)
            print(f"\tkappa e=emotions a1={llm}, a2=human w={weight}, k={k:.2f}, ci=[{lower:.2f}, {upper:.2f}]")

        for emotion in Comparison().EMOTIONS:
            print(f'\nemotion: {emotion}')
            y_true, y_pred = get_emotions(llm_annotations, human_annotations, emotion=emotion)
            labels = np.union1d(y_true, y_pred)

            for weight in WEIGHTS:
                k, lower, upper = compute_kappa(y_true, y_pred, weights=weight)
                print(f"\tkappa e={emotion} a1={llm}, a2=human w={weight}, k={k:.2f}, ci=[{lower:.2f}, {upper:.2f}]")

        y_true, y_pred = get_stages(llm_annotations, human_annotations)
        labels = np.union1d(y_true, y_pred)
        print('\nstages:')
        for weight in WEIGHTS:
            k, lower, upper = compute_kappa(y_true, y_pred, weights=weight)
            print(f"\tkappa stages a1={llm}, a2=human w={weight}, k={k:.2f}, ci=[{lower:.2f}, {upper:.2f}]")

