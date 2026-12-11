"""
This program analyzes for the silver standard annotation

(C) 2023-2026 ErasmusMC, Rotterdam, the Netherlands
Erik M. van Mulligen
"""
import argparse
import numpy as np
import seaborn as sns
import pandas
from matplotlib import pyplot as plt
from src.Comparison.comparison import Comparison

def process(gold: str):
    human_annotations = Comparison().open(filename=gold)

    emotions = Comparison().EMOTIONS
    cancers = Comparison().CANCERS
    stages = Comparison().STAGES

    # emotions strict score matching
    for c, cancer in enumerate(cancers):
        df = pandas.DataFrame(columns=np.array(["emotion", "difference score", "annotator"]))

        counts = {emotion: [0] * 5 for emotion in emotions}
        for emotion in emotions:
            sum_score_per_emotion = 0
            total_score_per_emotion_count = 0
            for aid in human_annotations[cancer]['gold']:
                score = human_annotations[cancer]['gold'][aid][emotion]
                sum_score_per_emotion += score
                counts[emotion][score] += 1
                total_score_per_emotion_count += 1
            # print(f'{cancer},{emotion},{sum_score_per_emotion/total_score_per_emotion_count:.2f}')

        for emotion in emotions:
            res = ''
            for i in range(len(counts[emotion])):
                res += (',' if i > 0 else '') + str(counts[emotion][i])
            print(f'{cancer},{emotion},{res}')

    # disease stage
    for c, cancer in enumerate(cancers):
        counts = {stage: 0 for stage in stages}
        for stage in stages:
            count_per_stage = 0
            total_count_per_stage = 0
            for aid in human_annotations[cancer]['gold']:
                if human_annotations[cancer]['gold'][aid][stage]:
                    count_per_stage += human_annotations[cancer]['gold'][aid][stage]
                    counts[stage] += 1
                total_count_per_stage += 1
        for stage in stages:
            print(f'{cancer},{stage},{counts[stage]}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        prog='analyze_gold.py',
        description='This program retrieves the gold annotation from the human gold standard and computes the stdev given this mean.',
        epilog='(C) 2023-2026 ErasmusMC')

    parser.add_argument('-i', '--gold', type=str, help='gold input Excel file')
    args = parser.parse_args()

    if args.gold is not None:
        process(gold=args.gold)
    else:
        parser.print_help()