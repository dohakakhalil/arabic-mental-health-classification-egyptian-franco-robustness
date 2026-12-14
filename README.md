# Dialect and Script Robustness of Arabic Mental-Health Question Classification

**Course:** Natural Language Processing (Master's), GIU, Milestone 1
**Task:** multi-label question-type classification on MentalQA (AraHealthQA 2025, Track 1, Subtask 1)

## Research question

Arabic mental-health classifiers are trained and evaluated on questions written in Modern Standard
Arabic (MSA). Egyptian users often write the same question in **Egyptian Arabic** or in
**Franco-Arabic** (Arabic in Latin letters and digits, e.g. `3andy 2ala2`).

> How much do frozen-embedding, fine-tuned encoder and LLM classifiers lose when the *same* question
> is written in Egyptian Arabic or in Franco, and do cheap input normalisations (rule-based
> transliteration, LLM translation to MSA) recover the loss?

## Main result (Milestone 1)

Weighted F1 on the 150 original test questions, and the drop (in wF1 points) when the same
questions are rewritten. 95% paired-bootstrap confidence intervals (1,000 resamples) are in
`results/limitation_table.md`. `*` = the interval excludes 0. Positive = worse than original.

| Model | Type | wF1 original | Drop Egyptian | Drop Franco | Drop Franco→translit | Drop Franco→MSA |
|---|---|---|---|---|---|---|
| bge-m3 + LR | embedding | 0.565 | +1.2 | **+20.8\*** | +4.0 | −0.6 |
| Qwen3-Embedding-0.6B + LR | embedding | 0.580 | +0.0 | **+16.8\*** | +7.5\* | +0.0 |
| multilingual-e5-large-instruct + LR | embedding | 0.571 | +1.4 | **+22.0\*** | +6.7\* | +1.6 |
| MARBERTv2 (3 seeds) | encoder | 0.545 | +0.6 | **+8.2\*** | +7.6\* | +1.5 |
| CAMeLBERT-mix (3 seeds) | encoder | 0.565 | −2.4 | **+5.0\*** | +5.2\* | −2.6 |
| XLM-R large (3 seeds) | encoder | 0.550 | +0.3 | +0.9 | −0.2 | +0.2 |
| Qwen3-8B, zero-shot | LLM | 0.570 | −0.9 | **+7.1\*** | +1.4 | +0.2 |
| Qwen3-8B, 8-shot | LLM | 0.570 | −1.1 | **+6.0\*** | +0.6 | +0.6 |
| Gemma-3-4B, zero-shot | LLM | 0.534 | −1.0 | +2.0 | +3.5 | −2.7 |
| Gemma-3-4B, 8-shot | LLM | 0.591 | +0.5 | **+11.0\*** | +13.4\* | +3.2\* |

Reference points: always predicting `{B}` (the official majority baseline) gives wF1 0.236 /
Jaccard 0.396; always predicting all seven labels gives wF1 **0.583** but Jaccard only **0.248**.
Weighted F1 alone therefore rewards over-prediction, so every model is also reported with Jaccard
(`results/summary.csv`), and thresholds are tuned on the dev split on the mean of the two.

**Findings so far**
1. **Franco is the problem, Egyptian is not.** No model loses significantly on Egyptian
   Arabic-script rewrites; 8 of 10 classifiers lose significantly on Franco, by up to 22 wF1 points.
2. **Frozen multilingual embeddings are the most fragile** (17–22 points). Fine-tuned XLM-R large
   and zero-shot Gemma-3-4B are the only classifiers without a significant Franco drop.
3. **LLM translation of Franco to MSA recovers almost all of the loss** (only one significant drop
   left, 3.2 points), but costs an extra LLM call per question at inference time. Rule-based
   transliteration recovers only part of it, and makes 8-shot Gemma worse.
4. **Nile-Chat-4B (zero-shot) degenerates**: it often answers with all seven labels (wF1 0.584,
   Jaccard 0.25, i.e. the all-labels baseline), so it is reported but not used as a reference LLM.

## Data

| Split | Source | n |
|---|---|---|
| train / dev | MentalQA Subtask 1 train data, split 300 / 50 with seed 42 | 300 / 50 |
| test (original) | official AraHealthQA 2025 test set | 150 |
| test (Egyptian, Franco) | **new**: rewrites of the 150 test questions | 150 + 150 |
| test (derived) | `franco_translit` (rules), `egyptian2msa`, `franco2msa` (LLM) | 3 × 150 |

* **Source and licence.** MentalQA (Alhuzali et al., 2024), MIT licence, downloaded from
  `github.com/hasanhuz/MentalQA` pinned to commit `48a2d9b`. The rewrites in `data/rewrites/` and
  `data/forms/` are released under the same licence with attribution.
* **Personal data.** Only the questions and labels are used; the answers are dropped. E-mail
  addresses, URLs and phone numbers are masked (none were found in the questions).
* **How the rewrites were made.** Nile-Chat-4B (Shang et al., 2025), an Egyptian LLM trained on
  Arabic and Latin script, drafted an Egyptian and a Franco version of each test question
  (greedy decoding, two in-prompt examples). It was chosen over Qwen3-8B after a side-by-side check
  on 5 questions: Qwen3's "Egyptian" drafts stayed in MSA and its Franco drafts lost the meaning.
  The drafts were then reviewed by the author, a native speaker of Egyptian Arabic.
* **Statistics.** `results/data_stats.csv` (lengths, Latin-script share, label counts) and
  `results/tokenizer_fertility.csv` (subword tokens per word for every model).
  Labels per question: 1.73 on test. Labels A (diagnosis) and B (treatment) dominate; F and Z are
  rare (6 and 3 test questions).

### Status and known limitations of this milestone

* Results were computed on the reviewed drafts. 17 Franco items still contain some Arabic-script
  words, flagged automatically in the notebook (step 6); they will be corrected and all results
  recomputed for Milestone 2.
* Inter-annotator agreement (two annotators, 50-item sample, quadratic Cohen's kappa for meaning
  preservation and naturalness) is in progress and will be reported in Milestone 2. The annotation
  sheets are in `data/annotation/`.
* Nile-Chat-4B was run zero-shot on four of the six forms only; its 8-shot run was not completed.
* The proposed method (training on synthetic Egyptian and Franco questions, step 12 of the
  notebook) is implemented but not yet run on the final data.

## How to reproduce

Everything is in **one notebook**, `Milestone1_by_hand.ipynb`. It runs on Google Colab (T4) or
Kaggle (GPU T4 x2) without changes and detects which one it is on. Before every cell there is an
explanation of what it does.

1. Open the notebook in Colab (Runtime > Change runtime type > T4 GPU) or Kaggle.
2. Accept the Gemma licence at `huggingface.co/google/gemma-3-4b-it` and add a Hugging Face read
   token (Colab: cell 0.4; Kaggle: a secret called `HF_TOKEN`).
3. Run the cells in order. Heavy cells skip any result that already exists in `results/runs/`, so
   a disconnected session can be resumed.

| Result | Notebook step | Output file |
|---|---|---|
| Download and pin MentalQA | 1.1 | `data/raw/` |
| Cleaning, masking, 300/50/150 split | 2.3 | `data/processed/*.jsonl` |
| Data statistics | 2.5 | `results/data_stats.csv` |
| Tokenizer fertility | 2.6 | `results/tokenizer_fertility.csv` |
| Majority baselines | 3.4 | `results/runs/majority__*.json` |
| Choice of rewrite model (5-question check) | 5.2 | `data/rewrites/drafts_check/` |
| Egyptian and Franco drafts | 5.3 | `data/rewrites/drafts/`, `data/rewrites/test_*.tsv` |
| Review checks | 6 | printed in the notebook |
| Annotation sheets and agreement | 7.1, 7.3 | `data/annotation/`, `results/annotation_agreement.json` |
| Final test forms | 8 | `data/forms/test.{egyptian,franco}.jsonl` |
| Transliteration and MSA forms | 9.1, 9.2 | `data/forms/test.{franco_translit,egyptian2msa,franco2msa}.jsonl` |
| Embedding baselines | 10.2 | `results/runs/embedding__*.json` |
| Encoder baselines | 10.5 | `results/runs/encoder__*.json` |
| LLM baselines | 10.7 | `results/runs/llm__*.json` |
| Limitation table with bootstrap CIs | 11 | `results/limitation_table.md`, `results/summary.csv` |
| Proposed method v1 | 12 | `data/processed/train_aug.jsonl`, `results/runs/*__aug__*.json` |

Every file in `results/runs/` stores the prediction for every test item, so the tables in step 11
can be rebuilt on a CPU without rerunning any model.

## Experimental settings

| Setting | Value |
|---|---|
| Seeds | split 42; encoders 42, 43, 44 (mean and sd reported); embeddings and LLMs 42; bootstrap 0 |
| Model selection | threshold (0.05–0.95) and, for encoders, best epoch, chosen on dev only, by mean of weighted F1 and Jaccard |
| Embeddings | frozen, L2-normalised; one-vs-rest logistic regression, `class_weight=balanced`, C chosen on dev |
| Encoders | full fine-tuning, sigmoid head, BCE loss, AdamW, 10 epochs, 10% warm-up, fp16; lr 3e-5 (batch 16), XLM-R 1e-5 (batch 8) |
| LLMs | 4-bit NF4; greedy decoding; label descriptions in the prompt; 8-shot examples drawn once (seed 42, every label covered) and shared by all forms; unparseable replies fall back to label B and are counted |
| Gemma-3 / Nile-Chat | computed in float32 (float16 overflows on T4 and returns empty replies) |
| Metrics | weighted F1 and sample-averaged Jaccard (the AraHealthQA 2025 metrics), plus micro and macro F1 |
| Significance | paired bootstrap over test items (Koehn, 2004), 1,000 resamples, 95% interval |
| Hardware | one NVIDIA T4 (16 GB), Google Colab |

## Repository layout

```
Milestone1_by_hand.ipynb   all code, with an explanation before every cell
requirements.txt
data/
  processed/               train / dev / test (original) after cleaning
  rewrites/                LLM drafts and the reviewed test_egyptian.tsv / test_franco.tsv
  forms/                   test set in every form (jsonl, same ids and labels as the original)
  annotation/              annotation sheets and guidelines
results/
  runs/                    one json per model x form x seed, with per-item predictions
  limitation_table.md      scores and drops with confidence intervals
  summary.csv              weighted F1 and Jaccard, mean and sd over seeds
  data_stats.csv, tokenizer_fertility.csv
report/
  references.bib, tables.tex
```

`data/raw/` (the pinned MentalQA clone) is not committed; step 1.1 downloads it.

## Use of AI tools

Following the course rules: the code in the notebook was written with the help of an AI assistant
(Claude) and was run, checked and adapted by the author. The Egyptian and Franco drafts were
generated by Nile-Chat-4B and reviewed by the author. The report text is the author's own; an AI
assistant was used for language editing only.

## References

* Alhuzali, Alasmari and Alsaleh (2024). MentalQA: An Annotated Arabic Corpus for Questions and Answers of Mental Healthcare. *IEEE Access* 12.
* Alhuzali et al. (2025). AraHealthQA 2025: The First Shared Task on Arabic Health Question Answering. arXiv:2508.20047.
* Shang et al. (2025). Nile-Chat: Egyptian Language Models for Arabic and Latin Scripts. *ArabicNLP 2025*.
* Shazal, Usman and Habash (2020). A Unified Model for Arabizi Detection and Transliteration using Sequence-to-Sequence Models. *WANLP 2020*.
* Faisal et al. (2024). DIALECTBENCH: An NLP Benchmark for Dialects, Varieties, and Closely-Related Languages. *ACL 2024*.
* Abdul-Mageed, Elmadany and Nagoudi (2021). ARBERT & MARBERT: Deep Bidirectional Transformers for Arabic. *ACL-IJCNLP 2021*.
* Inoue et al. (2021). The Interplay of Variant, Size, and Task Type in Arabic Pre-trained Language Models. *WANLP 2021*.
* Conneau et al. (2020). Unsupervised Cross-lingual Representation Learning at Scale. *ACL 2020*.
* Koehn (2004). Statistical Significance Tests for Machine Translation Evaluation. *EMNLP 2004*.

## Licence

Code: MIT (see `LICENSE`). Data: MentalQA is MIT-licensed; the rewrites are derived from it and
released under the same licence.
