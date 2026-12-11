# ROADMAP — Assignment 1: Unfair Clause Detection

This file is the progress log and must be updated **at every change** to the project. For each entry:
- **what** was done;
- **how** (files, functions, choices);
- **what is missing**.

The project plan (decisions and rationale) is in [PLAN.md](PLAN.md); this file only tracks the state.

Legend: ✅ done · 🔄 in progress · ⬜ to do · ⏸ on hold · 👤 students only (AI not allowed)

---

## Summary

| # | Task | Points | Status |
|---|---|---|---|
| 0 | Setup (config, MODE, Drive, W&B, seeds) | — | ✅ |
| 1 | Corpus | 0.25 | ✅ |
| 2 | Cleaning and label analysis | 0.25 | ✅ |
| 3 | GloVe and OOV | 0.25 | ✅ |
| 4 | Baseline and stacked BiLSTM | 0.25 | ✅ |
| 5 | Training and evaluation over 3 seeds | 0.5 | ✅ |
| 6 | LEGAL-BERT (HF Trainer) | 0.5 | ✅ |
| Bonus | 7.1–7.7 Extensions (learning-rate schedule in 7.3), with comments | bonus | ✅ |
| Bonus | RoBERTa (7.4) and control variant `constant-p5` (7.3): trained and commented | bonus | ✅ |
| — | Notebook fully executed and saved (`train` run of 09/12) | — | ✅ |
| — | Optional: re-run in `MODE="download"`, without training logs in the outputs | — | ⬜ |
| — | Predictions kept on Drive only, not versioned in git (decision of 09/12) | — | ✅ |
| — | Test in `MODE="download"` on a new runtime | — | ✅ |
| 7 | Error analysis | 1.0 | 👤 ⬜ |
| 8 | PDF report (max 2 pages) | 1.0 | 👤 ⬜ |

---

## Done

### Repository setup — 2026-12-01 (`99e0874`, `9d9cb53`)
- **What**: the repository structure was created.
- **How**:
  - `.gitignore` excludes `data/`, `artifacts/weights/`, `artifacts-debug/`, `wandb/`, `hf_runs/` and the weights;
  - [requirements.txt](requirements.txt) for local use on CPU;
  - [README.md](README.md) explains how to run on Colab and where to find the weights and W&B;
  - [PLAN.md](PLAN.md) collects the project decisions;
  - [artifacts/vocab/vocab.json](artifacts/vocab/vocab.json) is versioned.

### Section 0 — Setup
- **What**: central configuration and artifacts infrastructure.
- **How**:
  - `CFG`, 3 seeds (42, 1337, 2024);
  - modes and flags:
    - `MODE` = `download` (default) / `train`, settable with the `A1_MODE` variable;
    - `DEBUG_SUBSET`, settable with `A1_DEBUG`;
    - `FETCH_WEIGHTS`;
  - `seed_everything`;
  - GPU memory growth for TF;
  - W&B: team `ielofrancescogiuseppe-universit-di-bologna`, project `Assignment1_NLP`;
  - Drive: writing through the Google Drive API, reading with gdown;
  - a run is considered complete if `preds/<run>/results.json` exists.

### Tasks 1–3 — Corpus, cleaning, GloVe
- **What**: loading of the splits, text cleaning, label analysis, vocabulary, embedding matrix and OOV report.
- **How**:
  - **Cleaning**:
    - regex pipeline: PTB brackets, quotes, clitics, numbering, whitespace;
    - WordNet lemmatization with POS tagging:
      - lemmatization reduces each word to its lemma, i.e. its dictionary form (`terminates` → `terminate`, `was` → `be`), and so reduces the vocabulary;
      - `WordNetLemmatizer` (NLTK) needs the part of speech: without it, it treats everything as a noun (`terminated` stays unchanged, `us` becomes `u`);
      - `nltk.pos_tag` assigns Penn Treebank tags, which `get_wordnet_key` maps to noun, verb, adjective and adverb;
      - only these 4 categories are lemmatized: pronouns, modals (`may`, `shall`) and negations stay unchanged because they carry signal;
      - tagging happens before the clitics are reattached, because the tagger is trained on PTB tokens;
      - known error: `cookies` → `cooky`;
      - it applies only to the BiLSTM text (`text_clean`); the transformers receive the non-lemmatized text;
    - no stopword list;
    - `text_clean` goes to the BiLSTMs, `text_bert` to the transformers.
  - **Imbalance**: `pos_weight = sqrt(neg/pos)`, plus per-category thresholds tuned on validation.
  - **Vocabulary** (9,027 tokens): training tokens ∪ validation/test tokens that GloVe can embed. OOV tokens get the mean of their parts if they are compounds, otherwise a random vector on the scale of GloVe; `<UNK>` is static.
  - **OOV**:
    - 1.12% of the training occurrences;
    - `<UNK>` accounts for 0.39% of the occurrences on validation and 0.57% on test.

### Tasks 4–5 — BiLSTM
- **What**: baseline and stacked models, 3 seeds each.
- **What a BiLSTM is**:
  - **LSTM** (*Long Short-Term Memory*, Hochreiter & Schmidhuber 1997): the short-term memory of RNNs, i.e. the state `h` that changes at every token, made able to last long thanks to the cell `c`. It is a recurrent network that reads the clause one token at a time and updates a hidden state `h`. It has a memory cell `c` and 3 gates (forget, input, output), which avoid the vanishing gradient of simple RNNs and let it remember distant words;
  - **bidirectional**: two independent LSTMs, one reading forwards and one backwards. The two final states are concatenated (128 + 128 = 256), so the sentence vector contains both the left and the right context;
  - **baseline**: `Embedding(9027×100, GloVe, frozen, mask_zero)` → `Bidirectional(LSTM(128))` → `Dense(5)`. About 236k trainable parameters;
  - **stacked**: `Embedding` → `Bidirectional(LSTM(128, return_sequences=True))` → `Bidirectional(LSTM(128))` → `Dense(5)`. The first layer passes the state of every token to the second, not only the last one. About 630k trainable parameters;
  - **output**: 5 logits, one per category, with an independent sigmoid at inference (multi-label);
  - the layers are fixed by the assignment (FAQ); the hyper-parameters are free.
- **Adam optimiser** (*Adaptive Moment Estimation*):
  - for every weight it keeps the moving average of the gradients `m` (momentum, β₁ = 0.9) and of the squared gradients `v` (β₂ = 0.999), with bias correction in the first steps;
  - update: `w ← w − lr · m̂ / (√v̂ + ε)`. The effective step differs for every weight: small where the gradients are large or unstable, larger where they are small or rare;
  - the global `lr` stays fixed (1e-3) unless a scheduler is used. The ablation tried cosine and plateau schedules, without significant improvements;
  - the transformers use **AdamW** (Adam with decoupled weight decay, 0.01) and a schedule with a 10% linear warm-up followed by a linear decay to 0.
- **How**:
  - Keras 3 with frozen 100d GloVe embeddings;
  - `h=128`, dropout 0.2, Adam 1e-3, batch 64;
  - early stopping on the validation macro-F1 through `MacroF1Callback`;
  - `WeightedBCE(pos_weight)`.
- **Results** (macro-F1 with tuned thresholds, test): baseline 55.9 ± 1.0, stacked 56.6 ± 3.5. The best on validation is the stacked model.

### Task 6 — LEGAL-BERT
- **What**: `nlpaueb/legal-bert-base-uncased`, 3 seeds.
- **How**:
  - HF `Trainer` with `compute_loss_func=weighted_bce_torch` and `max_length=256`;
  - learning rate 2e-5, 4 epochs, 10% warm-up followed by linear decay, fp16;
  - weights saved as fp16 safetensors.
- **Results**: test 70.1 ± 1.7 (tuned thresholds), 72.3 ± 1.5 at threshold 0.5.

### Extensions (bonus) — 2026-12-01, 2026-12-03, 2026-12-09 (`0e69425`, `6cb77b8`, `81adc18`, `f2762f7`)
Test macro-F1 with tuned thresholds; every comparison has a "Comments." cell in the notebook.
- **7.1 Imbalance strategies**:
  - `no-weighting` 61.6, `full-ratio` 43.6 and `oversampling` 58.8, against 56.6 for the √ratio weighting;
  - `full-ratio` is significantly worse; the √ratio weighting brings no measurable gain over threshold tuning alone.
- **7.2 Law2Vec vs GloVe**: 55.8 against 56.6, not significant. Law2Vec covers the vocabulary worse (3.1% of the training tokens missing against 1.1%). The Law2Vec download resumes where it stopped and has an MD5 check.
- **7.3 Learning-rate schedule** (stacked BiLSTM), moved from Section 5 on 09/12:
  - variants: constant-clip, plateau-loss, plateau-f1, cosine, plateau-loss-clip, cosine-clip, all with patience 5;
  - control `constant-p5` (patience 5 only): +0.9 on validation, unchanged on test (56.6, p = 0.99);
  - variants against `constant-p5`: between −1.2 and +1.0 on validation, between +0.2 and +1.4 on test, none significant: the constant learning rate is kept.
- **7.4 bert-base-uncased and roberta-base**: test 71.0 and 71.7 against 70.1 for LEGAL-BERT (validation 67.7 and 66.9 against 68.5), not significant (p = 0.59 and 0.44).
- **7.5 Document context**: 73.1 ± 0.5. +2.9 over LEGAL-BERT, with p = 0.053, hence not significant; no gain on validation.
- **7.6 Summary** of all the models: the best on validation is LEGAL-BERT (68.5).
- **7.7 Paired bootstrap**:
  - 10,000 resamples, Bonferroni correction over 16 comparisons (threshold 0.0031), including those of the schedule and of RoBERTa;
  - only LEGAL-BERT vs BiLSTM (+13.5) and stacked vs `full-ratio` (+13.0) are significant.

### Reorganisation of Section 7 — 2026-12-09 (`81adc18`)
- **What**: Section 7 was reordered and completed; no new run, no result changed.
- **How**:
  - the schedule ablation (previously at the end of Section 5) became 7.3; its runs keep the same names, so they are reloaded from Drive;
  - the isolated cell with its bootstrap was removed: its 6 comparisons are now in the table of 7.7;
  - numbering: bert-base 7.3 → 7.4, context 7.4 → 7.5, summary 7.5 → 7.6, bootstrap 7.6 → 7.7;
  - "Comments." cells added below the results of every extension;
  - notebook index, introductory table of Section 7, text of Task 2b and Task 4 aligned;
  - `MODE` default actually set to `"download"` in the versioned notebook.
- **Outcome**: the outputs of the new or modified cells were generated by the `train` run of 09/12.

### RoBERTa and the control variant — 2026-12-09 (`f2762f7`)
- **What**: code to cover the fifth bonus suggestion ("other models from HuggingFace") and to remove the unbalanced patience comparison in 7.3.
- **How**:
  - 7.4: `roberta-base` added to `GENERAL_TRANSFORMERS`, next to `bert-base-uncased`; text with a table of the three models; tokenizer comparison with a leading space (as inside a sentence);
  - 7.3: `constant-p5` variant (constant learning rate, patience 5); the differences in the table are computed from `constant-p5`;
  - 7.7: 16 comparisons (`constant-p5` vs reference, the 6 schedules vs `constant-p5`, LEGAL-BERT vs roberta-base); the Bonferroni threshold in the text is no longer a fixed number;
  - introductory table of Section 7 with a column for the assignment suggestion covered by each extension;
  - code lines longer than 120 characters wrapped (Sections 2, 3, 5, 6), without changing the behaviour;
  - README: `download` default, notebook contents, 51 runs, note on the Law2Vec download.
- **Outcome** (09/12, `train` run on Colab): the 6 runs are trained and uploaded to Drive; comments of 7.3, 7.4, 7.6 and 7.7 updated with the new numbers; the temporary `%env` cell was removed from the executed notebook.

### "Colleague" test in `MODE="download"` — 2026-12-03
- **What**: the notebook runs to the end in download mode, without training.
- **How**:
  - new Colab runtime, with the `MODE="download"` default (changed the same day);
  - predictions and vocabulary downloaded from Drive with gdown;
  - outcome reported by the student: "everything works".
- **What is missing**:
  - the outputs of that run stayed on Colab: the versioned notebook has the outputs of the `train` run of 09/12;
  - `artifacts/preds/` is not versioned: the predictions are downloaded from Drive (decision of 09/12).

---

## To do

### ⬜ Optional: re-run in download mode
- The versioned notebook is fully executed, but with the outputs of the `train` run: training logs in the cells of 7.3 and 7.4 and login messages from W&B and Drive.
- For cleaner outputs: *Run all* on Colab in `MODE="download"` (the default), then File → Download .ipynb and commit.
- Note: if `gdown` fails with "Cannot retrieve the public link of the file", change runtime (*Disconnect and delete runtime*) and retry.

### 👤 Task 7 — Error analysis (AI not allowed)
* **Available material**:
  * `artifacts/preds/<run>/probs.npz` and `results.json` (thresholds, metrics, history), downloaded from Drive by Section 0 (on Colab, or locally in `download` mode);
  * tables of Tasks 5, 6 and 7 (including significance tests);
  * learning curves on W&B.

* **Planned content** (evaluated on the test set; mean over 3 seeds for aggregate metrics, cross-seed agreement for systematic errors):
  1. **Quantitative overview**:
     * per-category confusion matrices and Precision-Recall curves (with AP/PR-AUC) for `legal-bert` vs `bilstm-stacked`.
  2. **Threshold stability and calibration**:
     * robustness of the thresholds tuned on validation (validation vs test F1-vs-threshold curves, explaining the drop of `legal-bert` from 72.3% to 70.1%);
     * why `no-weighting` outperforms `bilstm-stacked` on test (probability distributions/calibration, PR-AUC, precision–recall trade-off).
  3. **Error structure**:
     * confusion between `CR` and `TER` (and `CH`–`TER` cross-errors);
     * multi-label cases (exact vs partial match on the 12 test clauses with 2+ labels);
     * per-document error distribution across the 10 test contracts (`document_ID`);
     * effect of OOV (`<UNK>` and random-init) words on `bilstm-stacked`.
  4. **Qualitative clause inspection**:
     * systematic false positives and false negatives of `legal-bert` (high-confidence errors shared across all 3 seeds, grouped by recurring patterns);
     * where `legal-bert` beats `bilstm-stacked` (clauses recovered by the transformer);
     * effect of neighbouring context (`legal-bert-context` vs `legal-bert`: resolved references vs context contagion).

### 👤 Task 8 — PDF report (AI not allowed)
- **Template**: `nlp-course-material/2024-2025/report_LaTeX_template.zip`, to be placed in `report/`.
- **Constraints**: at most 2 pages, with the link to the Drive folder of the weights.

---

## Change log

| Date | Commit | Change |
|---|---|---|
| 2026-12-01 | `99e0874` | First commit: assignment text |
| 2026-12-01 | `9d9cb53` | Solution notebook, PLAN, README, vocabulary |
| 2026-12-01 | `2c1e5c9` | Executed notebook (Tasks 1–6) |
| 2026-12-01 | `0e69425` | Extensions section 7.1–7.6, PLAN update |
| 2026-12-03 | `6cb77b8` | Learning-rate schedule ablation, bootstrap, resumable Law2Vec download |
| 2026-12-03 | `a558cbc` | ROADMAP.md created |
| 2026-12-03 | — | `MODE` default from `"train"` to `"download"` in the configuration cell (on Colab only; versioned in `81adc18`) |
| 2026-12-03 | `a558cbc` | ROADMAP: explanation of WordNet lemmatization with POS tagging |
| 2026-12-03 | `a558cbc` | ROADMAP: explanation of BiLSTMs (LSTM, bidirectional, baseline and stacked architectures) |
| 2026-12-03 | `a558cbc` | ROADMAP: meaning of the acronym LSTM |
| 2026-12-03 | `a558cbc` | ROADMAP: how Adam and AdamW work, adaptive learning rate vs schedulers |
| 2026-12-03 | — | `MODE="download"` test on Colab passed (reported by the student) |
| 2026-12-09 | `81adc18` | Section 7 reorganised: LR schedule in 7.3, single bootstrap table in 7.7 (14 comparisons), comments on every extension |
| 2026-12-09 | `81adc18` | `MODE` default set to `"download"` in the versioned notebook; PLAN.md aligned |
| 2026-12-09 | `f2762f7` | RoBERTa (7.4) and control variant `constant-p5` (7.3) added to the code, 16 comparisons in the bootstrap; suggestion column in 7.0 |
| 2026-12-09 | `f2762f7` | README updated (`download` default, contents, Law2Vec); long code lines wrapped |
| 2026-12-09 | — | `train` run on Colab: `roberta-base` and `bilstm-stacked-constant-p5` trained (6 runs); Drive download succeeded after a runtime change |
| 2026-12-09 | — | Comments of 7.3, 7.4, 7.6 and 7.7 updated; executed notebook saved without the temporary `%env` cell |
| 2026-12-09 | — | README translated into English (same content, plus the note on the "Cannot retrieve the public link" error) |
| 2026-12-09 | — | PLAN.md and ROADMAP.md translated into English |
| 2026-12-09 | — | Predictions kept on Drive only: README, PLAN, Paths table of the notebook and `.gitignore` updated |
