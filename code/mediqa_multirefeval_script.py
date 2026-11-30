"""Save and print evaluation scores, including per-language 3scoring means.

The 3scoring mean equally weights rater-unknown correlation, pairwise accuracy,
and relative-group-advantage correlation. Undefined means serialize as -100.0.
"""

import sys
import json

import pandas as pd
from scipy import stats
import numpy as np


EVAL_COLS_UNIQUE = [
    'encounter_id',
    'lang',
    'candidate',
    'candidate_author_id',
    'metric',
    'rater_id']

METRICS = ['disagree','completeness','factualaccuracy','relevance','overall']
LANGUAGES = ['en','zh']


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]

def get_correlations(x,y) :
    kendalltau, k_pval = stats.kendalltau(x, y)
    pearson, p_pval = stats.pearsonr(x, y)
    spearman, s_pval = stats.spearmanr(x, y)
    return kendalltau, pearson, spearman, k_pval, p_pval, s_pval

def organize_and_correlate( df_human, df_auto, rater_id_known=True ) :
    if rater_id_known and ('rater_id' in df_auto.columns):
        df_comb = pd.merge( df_human, df_auto, on=EVAL_COLS_UNIQUE )
    else:
        df_comb = pd.merge( df_human, df_auto.drop_duplicates(subset=EVAL_COLS_UNIQUE[:-1]), on=EVAL_COLS_UNIQUE[:-1] )
    print('Merged {} rows for rater_id_known={}'.format(len(df_comb), rater_id_known))
    return get_correlations( df_comb['value_x'], df_comb['value_y'] )

def score_correlations( df_human, df_auto, rater_id_known=True ) :
    results = {}

    for lang in LANGUAGES :

        meanmetrics = []

        for metric in METRICS :

            if (lang=='en') and (metric=='relevance'):
                continue
            print('Processing lang={} metric={}'.format(lang, metric))

            df_human_temp = df_human[ (df_human['lang']==lang) & (df_human['metric']==metric) ]
            df_auto_temp = df_auto[ (df_auto['lang']==lang)  & (df_auto['metric']==metric) ]
            print('Filtered human rows: {}, auto rows: {}'.format(len(df_human_temp), len(df_auto_temp)))
            
            kendalltau, pearson, spearman, k_pval, p_pval, s_pval = organize_and_correlate( df_human_temp, df_auto_temp, rater_id_known )

            results[ '{}-{}-{}-{}-{}'.format('ALL',lang,metric,rater_id_known,'kendalltau') ] = kendalltau
            results[ '{}-{}-{}-{}-{}'.format('ALL',lang,metric,rater_id_known,'pearson') ] = pearson
            results[ '{}-{}-{}-{}-{}'.format('ALL',lang,metric,rater_id_known,'spearman') ] = spearman
            results[ '{}-{}-{}-{}-{}'.format('ALL',lang,metric,rater_id_known,'mean') ] = np.mean( [kendalltau, pearson, spearman] )
            meanmetrics.append( results[ '{}-{}-{}-{}-{}'.format('ALL',lang,metric,rater_id_known,'mean') ] )

        results[ '{}-{}-{}-{}-{}'.format('ALL',lang,'ALL',rater_id_known,'mean') ] = np.mean( meanmetrics )

    return results


def _pairwise_preferences(df, group_cols):
    columns = group_cols + ['candidate_author_id', 'value']
    df = df[columns].copy()
    if df.isna().any().any():
        raise ValueError('Pairwise ratings must not contain missing identifiers or values')
    if df.duplicated(subset=group_cols + ['candidate_author_id']).any():
        raise ValueError('Pairwise ratings must have one value per candidate author and group')
    df['value'] = pd.to_numeric(df['value'], errors='raise')
    if df['value'].isna().any():
        raise ValueError('Pairwise ratings must not contain missing values')

    pairs = pd.merge(df, df, on=group_cols, suffixes=('_first', '_second'))
    pairs = pairs[
        pairs['candidate_author_id_first'] < pairs['candidate_author_id_second']
    ].copy()
    pairs['preference'] = np.select(
        [pairs['value_first'] > pairs['value_second'],
         pairs['value_first'] < pairs['value_second']],
        ['FIRST_PREFERRED', 'SECOND_PREFERRED'],
        default='EQUAL',
    )
    return pairs[group_cols + [
        'candidate_author_id_first', 'candidate_author_id_second', 'preference'
    ]]


def _majority_preference(votes):
    counts = votes.value_counts()
    winners = counts[counts == counts.max()].index
    return winners[0] if len(winners) == 1 else 'EQUAL'


def score_pairwise_accuracy(df_human, df_auto):
    """Score all unordered author pairs against per-rater majority preferences.

    Duplicate ratings retain their first value, as in correlation scoring.
    Tied highest vote counts resolve to EQUAL. Only raters who rated both
    candidates vote; unmatched pairs or an empty comparison set raise an error.
    Language and metric summaries pool pairs rather than averaging encounters.
    """
    group_cols = ['encounter_id', 'lang', 'metric']
    pair_cols = group_cols + [
        'candidate_author_id_first', 'candidate_author_id_second'
    ]
    auto_pairs = _pairwise_preferences(
        df_auto.drop_duplicates(subset=EVAL_COLS_UNIQUE[:-1]), group_cols
    )
    human_pairs = _pairwise_preferences(
        df_human.drop_duplicates(subset=EVAL_COLS_UNIQUE),
        group_cols + ['rater_id'],
    )
    gold_pairs = (
        human_pairs.groupby(pair_cols)['preference']
        .agg(_majority_preference)
        .reset_index()
    )
    comparisons = pd.merge(
        auto_pairs, gold_pairs, on=pair_cols, how='outer',
        suffixes=('_auto', '_gold'), indicator=True, validate='one_to_one',
    )
    unmatched = comparisons['_merge'] != 'both'
    if unmatched.any():
        raise ValueError(
            'Automatic and gold pairwise instances do not match: {} unmatched pairs'
            .format(unmatched.sum())
        )
    if comparisons.empty:
        raise ValueError('No candidate pairs available for pairwise accuracy')

    comparisons['correct'] = (
        comparisons['preference_auto'] == comparisons['preference_gold']
    )
    results = {}
    for (lang, metric), group in comparisons.groupby(['lang', 'metric']):
        results['ALL-{}-{}-pairwise_accuracy'.format(lang, metric)] = float(
            group['correct'].mean()
        )
    for lang, group in comparisons.groupby('lang'):
        results['ALL-{}-ALL-pairwise_accuracy'.format(lang)] = float(
            group['correct'].mean()
        )
    results['ALL-ALL-ALL-pairwise_accuracy'] = float(comparisons['correct'].mean())
    print('Scored {} pairwise instances'.format(len(comparisons)))
    return results


def _relativegroup_advantages(df, group_cols):
    columns = EVAL_COLS_UNIQUE[:-1] + ['value']
    if 'rater_id' in group_cols:
        columns.append('rater_id')
    df = df[columns].copy()
    if df.isna().any().any():
        raise ValueError('Relative group ratings must not contain missing identifiers or values')
    if df.duplicated(subset=group_cols + ['candidate_author_id']).any():
        raise ValueError('Relative group ratings must have one value per candidate author and group')
    df['value'] = pd.to_numeric(df['value'], errors='raise')
    if not np.isfinite(df['value']).all():
        raise ValueError('Relative group ratings must contain finite numeric values')

    groups = df.groupby(group_cols)['value']
    means = groups.transform('mean')
    stds = groups.transform(lambda values: values.std(ddof=0))
    df['value'] = (df['value'] - means) / stds.where(stds != 0, 1.0)
    return df


def score_relativegroupadv_correlations(df_human, df_auto):
    """Correlate candidate advantages after within-encounter normalization.

    Use population standard deviation across authors for each language/metric.
    Zero-variance groups (including single candidates) have zero advantage.
    Normalize human ratings per rater before averaging by the full candidate
    key. Duplicates retain their first value; unmatched candidate keys raise.
    Undefined correlations use NaN, following existing score serialization.
    """
    group_cols = ['encounter_id', 'lang', 'metric']
    unique_cols = EVAL_COLS_UNIQUE[:-1]
    auto_advantages = _relativegroup_advantages(
        df_auto.drop_duplicates(subset=unique_cols), group_cols
    )
    human_advantages = _relativegroup_advantages(
        df_human.drop_duplicates(subset=EVAL_COLS_UNIQUE),
        group_cols + ['rater_id'],
    )
    human_advantages = (
        human_advantages.groupby(unique_cols)['value'].mean().reset_index()
    )
    comparisons = pd.merge(
        human_advantages, auto_advantages[unique_cols + ['value']],
        on=unique_cols, how='outer', suffixes=('_human', '_auto'),
        indicator=True, validate='one_to_one',
    )
    unmatched = comparisons['_merge'] != 'both'
    if unmatched.any():
        raise ValueError(
            'Automatic and gold relative group instances do not match: {} unmatched candidates'
            .format(unmatched.sum())
        )
    if comparisons.empty:
        raise ValueError('No candidates available for relative group correlations')

    results = {}
    metric_means = {}
    groups = list(comparisons.groupby(['lang', 'metric']))
    groups.append((('ALL', 'ALL'), comparisons))
    for (lang, metric), group in groups:
        print('Relative group correlations: lang={} metric={} candidates={}'.format(
            lang, metric, len(group)
        ))
        if len(group) < 2:
            print('Fewer than two candidates; relative group correlations are undefined')
            correlations = (np.nan, np.nan, np.nan)
        else:
            correlations = get_correlations(group['value_human'], group['value_auto'])[:3]
        prefix = 'ALL-{}-{}-relativegroupadv-'.format(lang, metric)
        for name, value in zip(('kendalltau', 'pearson', 'spearman'), correlations):
            results[prefix + name] = float(value)
        results[prefix + 'mean'] = float(np.mean(correlations))
        if lang != 'ALL':
            metric_means.setdefault(lang, []).append(results[prefix + 'mean'])
    for lang, means in metric_means.items():
        results['ALL-{}-ALL-relativegroupadv-mean'.format(lang)] = float(np.mean(means))
    return results


if __name__ == "__main__":

    if len(sys.argv)<3 :
        print('python: mediqa_multirefeval_script.py <human-eval-ratings> <auto-scorer-ratings>')
        sys.exit(0)

    fn_human = sys.argv[1]
    fn_auto = sys.argv[2]

    scores_path = sys.argv[3] if len(sys.argv) >=4 else 'scores.json'

    df_human = pd.DataFrame( read_jsonl(fn_human) )
    df_auto = pd.DataFrame(read_jsonl(fn_auto))

    print( 'Rows in human-ratings: {}'.format( len(df_human) ) )
    print( 'Rows in automatic-system-ratings: {}'.format( len( df_auto) ) )

    #check if all gold's dataset-lang-encounter_id-candidate_author_id-metric is in system
    #gross check if numbers are as expected
    if len( df_human.drop_duplicates(subset=EVAL_COLS_UNIQUE[:-1])) != len( df_auto.drop_duplicates(subset=EVAL_COLS_UNIQUE[:-1]) ) :
        print('Number of automatic metric ratings do not match the number of candidate-metric pairs')
        sys.exit(0)

    df_comb = pd.merge( df_human, df_auto, on=EVAL_COLS_UNIQUE[:-1] )
    print('Unique {} pairs: {}'.format(EVAL_COLS_UNIQUE[:-1], len(df_comb)))

    #score assuming rater_id known 
    scores_raterk = score_correlations( df_human, df_auto, rater_id_known=True )

    #score assuming rater_id unknown 
    scores_raterunk = score_correlations( df_human, df_auto, rater_id_known=False )

    scores_pairwise = score_pairwise_accuracy(df_human, df_auto)
    scores_relativegroupadv = score_relativegroupadv_correlations(df_human, df_auto)

    scores = {**scores_raterk, **scores_raterunk, **scores_pairwise, **scores_relativegroupadv}
    for lang in LANGUAGES:
        scores['ALL-{}-ALL-3scoring-mean'.format(lang)] = float(np.mean([
            scores['ALL-{}-ALL-False-mean'.format(lang)],
            scores['ALL-{}-ALL-pairwise_accuracy'.format(lang)],
            scores['ALL-{}-ALL-relativegroupadv-mean'.format(lang)],
        ]))
    for key in scores.keys() :
        if pd.isna(scores[key]) :
            scores[key] = -100.0

    with open( scores_path, 'w' ) as f :
        json.dump( scores, f, indent=4 )

    print(json.dumps(scores, indent=4))