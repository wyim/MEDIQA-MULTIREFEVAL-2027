# MEDIQA MULTIREFEVAL 2027

Natural language generation evaluation remains a challenging problem, as assessing the quality of open-ended text requires quantifying aspects that are often subjective and preference-dependent. Evaluating open-ended medical responses introduces additional complexities, as clinical experts may differ in their medical opinions, communication styles, and recommendations for addressing patient concerns. Furthermore, with the rapid advancement of large language models (LLMs), AI-generated medical responses are increasingly approaching the quality of those produced by human experts, highlighting the need for more robust and nuanced evaluation methods.

To advance research in open-ended medical visual question answering (VQA) evaluation, we introduce the MEDIQA-MULTIREFEVAL 2027 shared task, building upon the datasets and evaluation frameworks of MEDIQA-WV 2025 and MEDIQA-EVAL 2026. For each wound-care VQA patient query, the challenge dataset will include evaluations from our or more medical experts across multiple dimensions, including overall quality and factual accuracy. Experts also provide their own accompanying reference responses and evaluation rubrics. The dataset will feature expert annotations in both Chinese and English.

This shared task aims to encourage the development of novel evaluation methods that leverage multiple expert references and perspectives. Beyond improving automatic evaluation, we hope to advance our understanding of medical expert preferences, inter-expert variability, and the role of diverse expert judgments in assessing medical responses. These insights may have broader implications for developing automatic evaluation metrics and reward functions for training and aligning medical AI systems.

CHALLENGE PLATFORM: https://www.codabench.org/competitions/18491/

WEBSITE: https://sites.google.com/view/mediqa2027/mediqa-eval

**References**
1. <ins>**Overview of the MEDIQA-EVAL 2026 Shared Task on Evaluation Metrics in Medical Multimodal Question Answering.**</ins> Asma Ben Abacha, Wen-wai Yim. Proceedings of the 8th Workshop on Clinical Natural Language Processing (Clinical NLP) @ LREC 2026. Proceedings of the 7th Clinical Natural Language Processing Workshop. https://aclanthology.org/2026.clinicalnlp-1.1/
2. <ins>**MORQA: Benchmarking Evaluation Metrics for Medical Open-Ended Question Answering.**</ins> Wen-wai Yim, Asma Ben Abacha, Zixuan Yu, Robert Doerning, Fei Xia, Meliha Yetisgen. LREC 2026. https://aclanthology.org/2026.lrec-1.396.pdf
3. <ins>**Overview of the MEDIQA-WV 2025 Shared Task on Woundcare Visual Question Answering.**</ins> Wen-wai Yim, Asma Ben Abacha, Meliha Yetisgen, Fei Xia. https://aclanthology.org/2025.clinicalnlp-1.3/
4. <ins>**WoundcareVQA: A multilingual visual question answering benchmark dataset for wound care.**</ins> Wen-wai Yim, Asma Ben Abacha, Robert Doerning, Chia-Yu Chen, Jiaying Xu, Anita Subbarao, Zixuan Yu, Fei Xia, M. Kennedy Hall, Meliha Yetisgen. J. Biomed. Informatics 170: 104888 (2025)


## Code and Evaluation

The evaluation will include several evaluations:

1. <ins>Calculating correlation with direct assessments for each language, and metric.</ins> We will also calculate two variants: with rater_id known and unknown.
2. <ins>Pairwise comparison accuracy.</ins> For each encounter, every two systems' values are compared: system A is better, system B is better, tie. Accuracy is calculated across all encounter and system-pairs. Among multiple experts, the final classification gold is taken using the majority vote amongst experts.
3. <ins>Relative group advantage correlations.</ins> Inspired by Group Relative Policy Optimization (GRPO), we calculate relative group advantage using a proposed automatic grader. We compare the relative advantage scores measured against expert's relative group advantage scores. Finally, we measure correlations of proposed grader versus experts.

Correlations will be calculated using pearson, kendall, and spearman coefficients.

Evaluation code can be found in: 
```
code/mediqa_multirefeval_script.py
```

Reference outputs should be in *.jsonl format with the following key, values:
```
encounter_id: the encounter_id
lang: language ('en' or 'zh')
candidate: text of the a candidate response
candidate_author_id: author_id of the candidate
metric: evaluation axis
rater_id: id of the human expert
value: value of the rating given for the metric by rater_id
reference: text of the gold answer written by rater_id
problem_complexity: problem complexity (easy, medium hard) rated by rater_id
```

System outputs should follow the same format as the reference and should at least include encounter_id, lang, candidate, candidate_author_id, metric, rater_id, and value.

In general, the first occuring instance combination of rater_id will be taken (aka setting assuming we don't know who did the rating). rater_id known version of the first metric will take into account all rows.

A system template will be provided for reference. To understand how to format the data, please take a look at scripts/create_sample_systemfiles-valid.ipynb.


## Reference dataset overview

Distinct encounter IDs and candidate author IDs, and total input rows, for each reference split and language. Distinct IDs are counted within each language; rows are not deduplicated.

| split   | lang   |   unique_encounters |   unique_candidate_author_ids |   total_rows |
|:--------|:-------|--------------------:|------------------------------:|-------------:|
| valid   | en     |                 105 |                             6 |         5880 |
| valid   | zh     |                 105 |                             6 |        13125 |
| test    | en     |                  93 |                             6 |         5580 |
| test    | zh     |                  93 |                             6 |        13950 |

## Valid reference

### Row counts by metric

Number of input rows for each distinct `metric` value, separately by `lang`. Counts within each language sum to that language's total rows in this split.

| lang   | metric          |   row_count |
|:-------|:----------------|------------:|
| en     | completeness    |        1260 |
| en     | disagree        |        2100 |
| en     | factualaccuracy |        1260 |
| en     | overall         |        1260 |
| zh     | completeness    |        2625 |
| zh     | disagree        |        2625 |
| zh     | factualaccuracy |        2625 |
| zh     | overall         |        2625 |
| zh     | relevance       |        2625 |

### Row counts by candidate_author_id

Number of input rows for each distinct `candidate_author_id` value, separately by `lang`.

| lang   | candidate_author_id   |   row_count |
|:-------|:----------------------|------------:|
| en     | SYSTEM001             |        1680 |
| en     | SYSTEM002             |        1680 |
| en     | SYSTEM003             |        1680 |
| en     | annotator1            |         420 |
| en     | annotator2            |         212 |
| en     | annotator3            |         208 |
| zh     | SYSTEM001             |        2625 |
| zh     | SYSTEM002             |        2625 |
| zh     | SYSTEM003             |        2625 |
| zh     | annotator1            |        2625 |
| zh     | annotator2            |        1325 |
| zh     | annotator3            |        1300 |

### Row counts by problem_complexity

Number of input rows for each distinct `problem_complexity` value, separately by `lang`.

| lang   | problem_complexity   |   row_count |
|:-------|:---------------------|------------:|
| en     | easy                 |        2898 |
| en     | hard                 |         602 |
| en     | medium               |        2380 |
| zh     | 中等                 |        4350 |
| zh     | 困难                 |         900 |
| zh     | 简单                 |        7875 |

### Row counts by value

Number of input rows for each distinct `value` value, separately by `lang`.

| lang   |   value |   row_count |
|:-------|--------:|------------:|
| en     |     0   |        2133 |
| en     |     0.5 |        1603 |
| en     |     1   |        2144 |
| zh     |     0   |        3213 |
| zh     |     0.5 |        3974 |
| zh     |     1   |        5938 |

### Joint row counts

Number of input rows for each combination of `lang`, `metric`, `candidate_author_id`, and `value`. Candidate authors are grouped into annotator1/annotator2/annotator3 together or OTHER; complexity is not an axis.

| lang   | metric          | candidate_author_id              |   value |   row_count |
|:-------|:----------------|:---------------------------------|--------:|------------:|
| en     | completeness    | OTHER                            |     0   |         282 |
| en     | completeness    | OTHER                            |     0.5 |         553 |
| en     | completeness    | OTHER                            |     1   |         425 |
| en     | disagree        | OTHER                            |     0   |         983 |
| en     | disagree        | OTHER                            |     1   |         277 |
| en     | disagree        | annotator1/annotator2/annotator3 |     0   |         572 |
| en     | disagree        | annotator1/annotator2/annotator3 |     1   |         268 |
| en     | factualaccuracy | OTHER                            |     0   |         116 |
| en     | factualaccuracy | OTHER                            |     0.5 |         459 |
| en     | factualaccuracy | OTHER                            |     1   |         685 |
| en     | overall         | OTHER                            |     0   |         180 |
| en     | overall         | OTHER                            |     0.5 |         591 |
| en     | overall         | OTHER                            |     1   |         489 |
| zh     | completeness    | OTHER                            |     0   |          67 |
| zh     | completeness    | OTHER                            |     0.5 |         780 |
| zh     | completeness    | OTHER                            |     1   |         728 |
| zh     | completeness    | annotator1/annotator2/annotator3 |     0   |         106 |
| zh     | completeness    | annotator1/annotator2/annotator3 |     0.5 |         696 |
| zh     | completeness    | annotator1/annotator2/annotator3 |     1   |         248 |
| zh     | disagree        | OTHER                            |     0   |        1410 |
| zh     | disagree        | OTHER                            |     1   |         165 |
| zh     | disagree        | annotator1/annotator2/annotator3 |     0   |         780 |
| zh     | disagree        | annotator1/annotator2/annotator3 |     1   |         270 |
| zh     | factualaccuracy | OTHER                            |     0   |         136 |
| zh     | factualaccuracy | OTHER                            |     0.5 |         386 |
| zh     | factualaccuracy | OTHER                            |     1   |        1053 |
| zh     | factualaccuracy | annotator1/annotator2/annotator3 |     0   |         224 |
| zh     | factualaccuracy | annotator1/annotator2/annotator3 |     0.5 |         366 |
| zh     | factualaccuracy | annotator1/annotator2/annotator3 |     1   |         460 |
| zh     | overall         | OTHER                            |     0   |         147 |
| zh     | overall         | OTHER                            |     0.5 |         767 |
| zh     | overall         | OTHER                            |     1   |         661 |
| zh     | overall         | annotator1/annotator2/annotator3 |     0   |         237 |
| zh     | overall         | annotator1/annotator2/annotator3 |     0.5 |         614 |
| zh     | overall         | annotator1/annotator2/annotator3 |     1   |         199 |
| zh     | relevance       | OTHER                            |     0   |          50 |
| zh     | relevance       | OTHER                            |     0.5 |         175 |
| zh     | relevance       | OTHER                            |     1   |        1350 |
| zh     | relevance       | annotator1/annotator2/annotator3 |     0   |          56 |
| zh     | relevance       | annotator1/annotator2/annotator3 |     0.5 |         190 |
| zh     | relevance       | annotator1/annotator2/annotator3 |     1   |         804 |

## Test reference

### Row counts by metric

Number of input rows for each distinct `metric` value, separately by `lang`. Counts within each language sum to that language's total rows in this split.

| lang   | metric          |   row_count |
|:-------|:----------------|------------:|
| en     | completeness    |        1116 |
| en     | disagree        |        2232 |
| en     | factualaccuracy |        1116 |
| en     | overall         |        1116 |
| zh     | completeness    |        2790 |
| zh     | disagree        |        2790 |
| zh     | factualaccuracy |        2790 |
| zh     | overall         |        2790 |
| zh     | relevance       |        2790 |

### Row counts by candidate_author_id

Number of input rows for each distinct `candidate_author_id` value, separately by `lang`.

| lang   | candidate_author_id   |   row_count |
|:-------|:----------------------|------------:|
| en     | SYSTEM001             |        1488 |
| en     | SYSTEM002             |        1488 |
| en     | SYSTEM003             |        1488 |
| en     | annotator1            |         372 |
| en     | annotator2            |         372 |
| en     | annotator3            |         372 |
| zh     | SYSTEM001             |        2325 |
| zh     | SYSTEM002             |        2325 |
| zh     | SYSTEM003             |        2325 |
| zh     | annotator1            |        2325 |
| zh     | annotator2            |        2325 |
| zh     | annotator3            |        2325 |

### Row counts by problem_complexity

Number of input rows for each distinct `problem_complexity` value, separately by `lang`.

| lang   | problem_complexity   |   row_count |
|:-------|:---------------------|------------:|
| en     | easy                 |        2625 |
| en     | hard                 |         660 |
| en     | medium               |        2295 |
| zh     | 中等                 |        6840 |
| zh     | 困难                 |         750 |
| zh     | 简单                 |        6360 |
