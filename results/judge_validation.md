# Judge validation

## Known gap

The committed `results/labels/judge_labels.jsonl` is a mock placeholder: its
transcripts come from the mock agent and its verdicts from the mock judge
(`mock-judge-v1`, which always returns false). Do not hand-label it; it cannot
validate the real GPT-4.1/Sonnet judge. After the real sweep, regenerate it with
`python -m gumiho.validate_judge --sample 100 --runs results/runs/<sweep>.jsonl`.

A genuine Cohen's kappa report requires human labelling of
`results/labels/judge_labels.jsonl`. That labelling has not happened yet, so no
agreement or accuracy claim is reported here.

The `python -m gumiho.validate_judge --report` code path is implemented and
unit-tested with synthetic hand-labelled fixtures for exact agreement, kappa,
confusion-matrix, and disagreement calculations. It has intentionally not been
run against the unlabelled records.
