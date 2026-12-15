# agent-orchestra evaluation

Tuned on dev: min_coverage=0.05, max_sentences_per_part=2. 16 compound test questions (8 pairs, 4 triples, 4 with a part the docs cannot answer).

| system | parts found (gold page cited) | all parts found | expected terms | unanswerable part flagged | whole answer refused | grounded | p50 ms | agent calls |
|---|---|---|---|---|---|---|---|---|
| single-pass | 0.573 | 0.312 | 0.167 | 0.0 | 0 | 1.0 | 8.9 | 1 |
| single-pass-big | 0.625 | 0.375 | 0.26 | 0.0 | 0.062 | 1.0 | 13.6 | 1 |
| multi-agent | 0.812 | 0.562 | 0.26 | 0.25 | 0 | 1.0 | 26.6 | 5.38 |
| multi-agent+review | 0.865 | 0.688 | 0.26 | 0.25 | 0 | 1.0 | 24.6 | 5.75 |
