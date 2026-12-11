"""
This program analyzes for each annotator the performance against the median of the
other annotators and computes the difference

per blog compute the stdev, the median (=gold) and the IQR,(Q3-Q1)

(C) 2023-2026 ErasmusMC, Rotterdam, the Netherlands
Erik M. van Mulligen
"""

import argparse
import statistics

import numpy as np

from src.Comparison.comparison import Comparison


def stage2index(stage):
    for index, s in enumerate(Comparison().STAGES):
        if s == stage:
            return index
    return -1


def process(silver: str):
    annotations = Comparison().open(filename=silver)

    emotions = Comparison().EMOTIONS
    cancers = Comparison().CANCERS
    stages = Comparison().STAGES
    annotators = [a for a in annotations[cancers[0]] if a != 'silver']

    # emotions strict score matching
    print(','.join(['cancer', 'emotion', 'aid', 'stdev', 'median', 'q3', 'q1', 'iqr']))
    for c, cancer in enumerate(cancers):
        for emotion in emotions:
            for aid in annotations[cancer]['gold']:
                scores = [annotations[cancer][annotator][aid][emotion] for annotator in annotators]
                stdev = statistics.stdev(scores)
                q3, median, q1 = np.percentile(scores, [75, 50, 25])
                iqr = q3 - q1

                print(f'{cancer},{emotion},{aid},{stdev},{median},{q3},{q1},{iqr}')

    # disease stage
    for c, cancer in enumerate(cancers):
        for aid in annotations[cancer]['gold']:
            scores = []
            for stage in stages:
                for a, annotator in enumerate(annotators):
                    if annotations[cancer][annotator][aid][stage]:
                        scores.append(stage2index(stage))

            stdev = statistics.stdev(scores)
            q3, median, q1 = np.percentile(scores, [75, 50, 25])
            iqr = q3 - q1

            print(f'{cancer},stages,{aid},{stdev},{median},{q3},{q1},{iqr}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        prog='analyze_different_runs_LLM.py',
        description='This program retrieves the gold annotation for the LLM and computes the contingency table for all runs.',
        epilog='(C) 2023-2026 ErasmusMC')

    parser.add_argument('-i', '--gold', type=str, help='gold input Excel file for LLM')
    args = parser.parse_args()

    if args.gold is not None:
        process(gold=args.gold)
    else:
        parser.print_help()