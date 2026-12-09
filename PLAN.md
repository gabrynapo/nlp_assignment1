# PLAN.md — Assignment 1: Unfair Clause Detection (ToS-100)

## Context

The assignment ([Assignment1-2627.ipynb](Assignment1-2627.ipynb)) asks for the **multi-label** classification (5 labels: `A`, `CH`, `CR`, `LTD`, `TER`) of Terms of Service clauses. The corpus is heavily imbalanced: 92.3% of the clauses carry no label at all. The tasks are:

1. Corpus (0.25)
2. Cleaning and label analysis (0.25)
3. GloVe and OOV handling (0.25)
4. BiLSTM and stacked BiLSTM (0.25)
5. Training and evaluation over ≥3 seeds (0.5)
6. LEGAL-BERT with the HF `Trainer` (0.5)
7. Error analysis (1.0, **AI not allowed**)
8. PDF report (1.0, **AI not allowed**)

There are also bonus points: all five suggestions of the assignment are covered (see the Bonus section).

Constraints and decisions already taken:
- **Compute**: Google Colab with a T4 GPU. This PC has no GPU.
- **BiLSTM**: Keras/TensorFlow (`tf.keras`). LEGAL-BERT uses the HF `Trainer`, i.e. PyTorch.
- **Weights**: shared with the colleagues through **gdown** from a Google Drive folder, so nobody has to retrain.
- **Tracking**: **Weights & Biases**, to follow both the current run and the previous ones.
- **Bonus**: `bert-base-uncased` and `roberta-base`, comparison of the imbalance strategies, Law2Vec vs GloVe, document context; in addition, a learning-rate schedule study and significance tests.

State of the repository:
- The data are already in `data/{train,validation,test}.csv` (columns `document_ID, document, text, A, CH, CR, LTD, TER`).
- Clause length in tokens: p50≈26, p95≈75, p99≈130, max 353.
- The local `.venv` is empty (Python 3.12). The remote is `github.com/gabrynapo/nlp_assignment1`.

## Course material to reuse (adapted, not copied blindly)

| What | Where | Note |
|---|---|---|
| Cleaning pipeline `reduce(lambda t,f: f(t), PIPELINE, text)` | `NLP26-notebooks/nlp-2026-main/NLP2603-DataPreprocessing.ipynb` (cells 29-33) | **Without** `remove_stopwords` and without `GOOD_SYMBOLS_RE` as it is, because it would remove `$ ( '` |
| Lemmatization `WordNetLemmatizer` + `pos_tag` → `get_wordnet_key` | NLP2603 (cell 24) | `nltk.download('wordnet','averaged_perceptron_tagger_eng','omw-1.4')` |
| `build_vocabulary`, `evaluate_vocabulary` | NLP2603 (cells 37-39) | Indices shifted by 1: PAD=0, UNK=1 |
| `load_embedding_model` (`gensim.downloader` `glove-wiki-gigaword-{d}`), `check_OOV_terms`, `build_embedding_matrix` (uniform ±0.05, `default_rng`) | `NLP2605-Embeddings.ipynb` (cells 65, 83-86) | The PAD (zeros) and UNK (static) rows must be added |
| HF multi-label setup: `Dataset.from_dict` with float labels, `DataCollatorWithPadding`, `problem_type='multi_label_classification'`, `compute_metrics` with sigmoid, `TrainingArguments` | `nlp-course-material/2026-2027/Tutorial/tutorial-2627.ipynb` (cells 25-65) | Free the memory between one seed and the next (cell 68). **No** lemmatization for LEGAL-BERT (cell 38) |
| `ConfusionMatrixDisplay` / `PrecisionRecallDisplay` plots, mean ± std with `ddof=1`, paired bootstrap | `NLP2604-LinearClassifiers.ipynb` (cells 25-74) | The bootstrap is material for the bonus |
| LaTeX template of the report | `nlp-course-material/2024-2025/report_LaTeX_template.zip` | |

Slides (PDF pages) to cite in the justifications:
- `NLP_course_slides_2026-02.pdf`:
  - p20-21: clitics as a tokenization problem;
  - p41: lowercasing must be justified;
  - p42-43: lemmatization.
- `-04`:
  - p21: stopwords do not necessarily improve performance;
  - p36: no accuracy with imbalanced classes;
  - p37: multi-label = one binary classifier per class;
  - p38: macro vs micro;
  - p40-41: significance tests.
- `-06`:
  - p7: pre-trained embeddings with gensim;
  - p39: OOV and subwords.
- `-10`:
  - p15: BERT has a 512-token context;
  - p26: head on [CLS], fine-tuning.

The RNN deck (07) is missing: the BiLSTM details (stacking, masking, dropout) follow standard Keras practice.

## Repository structure (target)

```
Assignment 1/
├── PLAN.md
├── README.md                    # how to run on Colab, link to the weights, link to W&B
├── Assignment1_solution.ipynb   # the ONLY code deliverable (self-contained)
├── Assignment1-2627.ipynb       # assignment text (unchanged)
├── requirements.txt             # local CPU use: pandas nltk gensim>=4.4 scikit-learn tensorflow torch transformers datasets accelerate wandb gdown matplotlib seaborn
├── data/                        # ignored by git, downloaded from Zenodo if missing
├── artifacts/                   # mirrors the shared Drive folder
│   ├── vocab/                   #   vocab.json                                   (in git)
│   ├── preds/<run_name>/        #   probs.npz (val/test), results.json (config, history, thresholds, metrics) (Drive only)
│   └── weights/<run_name>/      #   Keras: model.weights.h5 | HF: config.json + model.safetensors (Drive only)
└── report/                      # LaTeX of the report (written by the students)
```

The notebook is **single and self-contained**: it is the deliverable and must run on Colab without cloning external modules. Each section uses functions with short docstrings, and no temporary or commented-out cells are left at the end.

## Section 0 — Setup (first cell of the notebook)

- **Central configuration**:
  - `SEEDS = [42, 1337, 2024]`, `LABELS = ['A','CH','CR','LTD','TER']`, `MAX_LEN_LSTM = 128`, `MAX_LEN_BERT = 256`.
  - `CFG.wandb_project = "Assignment1_NLP"`, `CFG.wandb_entity = "ielofrancescogiuseppe-universit-di-bologna"` (shared W&B team).
  - `CFG.drive_folder_url` = https://drive.google.com/drive/folders/1uTaigySbBi1EItQV4d-wyDc04Hiay4fb
- **`MODE` flag**:
  - `"download"` (default, for whoever receives the notebook): `gdown` downloads the missing predictions and vocabulary (the weights only with `FETCH_WEIGHTS=True`) and skips every training.
  - `"train"`: trains **only the missing runs**, so training resumes smoothly after a Colab disconnection.
- **Install** on Colab: `pip install -q "gensim>=4.4" gdown wandb` (4.4 is needed for numpy 2). TF, torch and transformers are preinstalled.
- **GPU shared between TF and torch**: `tf.config.experimental.set_memory_growth(gpu, True)` right after importing TF; otherwise TF takes all the VRAM and LEGAL-BERT runs out of memory.
- **Seeds**: `seed_everything(seed)` calls `keras.utils.set_random_seed` and `transformers.set_seed`.
- **W&B**: `wandb.login(key=userdata.get('WANDB_API_KEY'))` using the Colab secrets. In `download` mode, `WANDB_MODE=disabled` instead.
- **Writing to Drive** (`train` on Colab only): no `drive.mount` and no shortcuts. The notebook writes into the linked folder through the Google Drive API (`google.colab.auth` + `googleapiclient`). Authorization and the write-permission check (`capabilities.canAddChildren`) happen at start-up. The folder must be shared as "anyone with the link", and the training account must be an editor.

### Artifacts workflow (Drive + git)

1. All the artifacts live in a local `artifacts/` folder (`/content/artifacts` on Colab), with the same structure as the Drive folder.
2. `save_run(run_name, ...)` writes the weights, the validation and test probabilities, the thresholds, the metrics and the history. Then `push_to_drive(...)` uploads the `weights/<run>` and `preds/<run>` folders to Drive.
3. A run is **complete** when `preds/<run>/results.json` exists. At start-up `fetch_artifacts()` downloads the missing predictions and vocabulary from Drive, so in `MODE="train"` a new runtime skips the runs already done and resumes from the missing ones.
4. **Git**: only `artifacts/vocab/` is versioned. `artifacts/preds/` and `artifacts/weights/` stay on Drive (decision of 09/12): the BERT checkpoints exceed GitHub's 100 MB file limit, and the predictions are downloaded by Section 0 whenever the notebook runs.
   - To work on the predictions locally, run Section 0 in `MODE="download"`: they are saved in `artifacts/preds/`, which git ignores.
   - The weights are downloaded with `FETCH_WEIGHTS=True` only when needed.
5. gdown and Drive limits:
   - one subfolder per run;
   - large files trigger Drive's virus-scan warning, which gdown handles;
   - the HF models are saved as **fp16 safetensors** (~220 MB each) to fit within Drive's 15 GB with 9 BERT runs.
   - If Drive hits its rate limit ("too many downloads"), simply retry later. The README mentions it.
6. Only `vocab.json` is stored, not the embedding matrix. The token→id mapping must be **identical** to the one used in training, while the matrix is not needed for inference because it is part of the weights.
7. The artifacts of `DEBUG_SUBSET` go to `artifacts-debug/` (ignored by git) and are never synchronised with Drive.

### W&B tracking

- One W&B run per (model × seed):
  - `wandb.init(project, entity, group=<experiment>, name=f"{exp}-s{seed}", config=hparams)`;
  - groups: `bilstm-baseline`, `bilstm-stacked`, `legalbert`, `bertbase`, `imb-*`, `law2vec`, `legalbert-ctx`.
- **Keras**: callback `wandb.integration.keras.WandbMetricsLogger`, plus a custom `MacroF1Callback` that computes the validation macro-F1 and per-category F1 at every epoch, logs them and uses them for early stopping and for restoring the best weights.
- **HF**: `report_to="wandb"`, `run_name=...`, `logging_steps=50`.
- **At the end of a run**: `wandb.summary` receives the final metrics (validation and test, @0.5 and with tuned thresholds) and the thresholds. The W&B UI can then compare the current run with the previous ones in the same group and show mean and deviation per group.
- The learning curves for the report are read from the `history` stored in `results.json` (this also works in download mode) or with `wandb.Api()`.

## Task 1 — Corpus

- `load_split(name)`: if the CSV is not in `data/`, it is downloaded from Zenodo (DOI 10.5281/zenodo.22691656, record API endpoint → files) and saved there.
- Only `document_ID, text, A, CH, CR, LTD, TER` are kept. The `*_targets` and `document` columns are dropped, and empty rows, if any, must be checked.
- Target `y = df[LABELS].to_numpy(np.float32)` with shape (N, 5).
- Statistics table per split: number of clauses, positives per category, clauses with 0/1/2+ labels. It must match the table of the assignment (15837 / 2548 / 2032).
- **No** re-splitting.

## Task 2a — Cleaning (for GloVe/BiLSTM; LEGAL-BERT receives text that is only de-PTB-ized)

Pipeline of regex functions applied in sequence (NLP2603 pattern):
1. `restore_brackets`: `-lrb-`→`(`, `-rrb-`→`)`, `-lsb-`/`-rsb-`→`[` `]`, `-lcb-`/`-rcb-`→`{` `}`.
2. `normalize_quotes`: ``` `` ```, `''`, `` ` `` → `"` or `'`.
3. `reattach_clitics`: `\s+('s|'re|'ve|'ll|'d|'m|n't)\b` → attached to the previous word.
4. `remove_numbering`: at the beginning of the clause `^\s*(\d+(\.\d+)*\.?|[a-z]\s?\)|\(?[ivx]+\)|[-•*])\s+`.
5. `normalize_whitespace` and removal of rare characters. `$ % ( ) ' -` are kept.
6. `lemmatize` with WordNet and POS tagging.

Decisions to justify in the notebook:
- **No stopword list**: modals (`may`, `shall`, `will`), negations (`not`, `n't`) and pronouns (`we`, `you`) carry the signal.
- Lemmatization does **not** touch the modals.
- For GloVe the final tokenization splits the clitics again (`do n't` → `do`, `n't` are valid GloVe tokens): compare the OOV rate with and without reattaching and pick the variant with fewer OOV.

No cache: cleaning the whole corpus takes ~18 s. Show 5 before/after examples, one per type of artefact.

Columns produced:
- `text_clean` (steps 1–6 plus clitic reattachment): goes to the BiLSTMs.
- `text_bert` (brackets, quotes, numbering, whitespace, clitics; neither lemmatization nor symbol removal): goes to the transformers.

Implementation: lemmatization only touches nouns, verbs, adjectives and adverbs, which avoids `us` → `u`. It runs before the clitics are reattached, because the POS tagger is trained on PTB tokens.

## Task 2b — Label analysis

- Positive rate of each category on the training set.
- 5×5 co-occurrence matrix (heatmap), with comments. Expected pairs: `CR`–`TER` and `CH`–`TER`.
- **Main strategy chosen: `pos_weight` in the BCE** with `pos_weight_c = neg_c/pos_c`, softened with a square root because `A` reaches ~210, which would make training unstable. **Per-category thresholds tuned on validation** are added on top.
  - Rationale: no data duplication (oversampling overfits the 75 `A` clauses), the same for BiLSTM and BERT, and it keeps the relative calibration.
  - The bonus compares this choice with the alternatives.

## Task 3 — Text encoding (GloVe)

- GloVe `glove-wiki-gigaword-100` through `gensim.downloader`. 100d so that the comparison with Law2Vec is fair; 300d can be tried as a hyper-parameter.
- Vocabulary = **union of the training tokens and GloVe**, restricted to the tokens that occur in the corpus:
  - `PAD=0`, `UNK=1`, then **all** the training tokens (most frequent first);
  - then the validation/test tokens that GloVe can embed, directly or by composition;
  - 9,027 tokens in total.
- Tokens missing from GloVe:
  - **composed**: if the token splits into a clitic, `-` or `/` and all the parts are in GloVe, its vector is the mean of the parts (`don't` → `do` + `n't`, `non-infringement`). 725 rows.
  - **random**: all the others get a normal vector with the per-dimension mean and standard deviation of GloVe, hence on the same scale as the pre-trained vectors. 917 rows.
- `<UNK>`: **static** vector, the mean of the GloVe vectors of the vocabulary. `<UNK>` and the validation/test-only tokens never occur in the training inputs, so they receive no gradient even with trainable embeddings.
- `vocab.json` goes into the artifacts. If the rebuilt vocabulary differs from the stored one, the notebook stops.
- Results of the OOV report:
  - **training set vs GloVe**: 18.5% of the types, but only 1.12% of the occurrences.
  - **`<UNK>` in validation and test**: 0.39% and 0.57% of the occurrences. Without the union with GloVe they would be 2.39% and 2.16%.
  - The OOV are mostly service names, legal vocabulary, e-mail addresses and URLs.
  - There is a WordNet lemmatization artefact: `cookies` → `cooky`.
- Encoding with **right** padding/truncation to `MAX_LEN_LSTM=128` (~99% of the clauses). Right padding is required by the cuDNN kernel with masking.

## Task 4 — Models (Keras)

- **Embedding**: in Keras 3 (Colab) the `weights=[...]` argument of the assignment's snippet no longer exists. Use `Embedding(vocab_size, d, embeddings_initializer=keras.initializers.Constant(E), mask_zero=True, trainable=cfg.trainable_emb)`.
- **Baseline**: `Embedding → Bidirectional(LSTM(h)) → Dense(5)`. The output is in logits; the sigmoid is applied at inference.
- **Stacked**: `Embedding → Bidirectional(LSTM(h, return_sequences=True)) → Bidirectional(LSTM(h)) → Dense(5)`.
- **Hyper-parameters** (free; the layers cannot be changed, FAQ):
  - `h=128`, input `dropout=0.2` on the LSTMs, `recurrent_dropout=0` to keep cuDNN;
  - Adam with lr 1e-3, batch 64, up to 20 epochs;
  - early stopping (native `EarlyStopping` with `restore_best_weights`) on `val_macro_f1` @0.5, which `MacroF1Callback` computes at every epoch; patience 3;
  - **frozen** embeddings: with 15k clauses, updating 0.9M parameters leads to overfitting. It is a hyper-parameter (`LSTMHyperparams.trainable_embeddings`).
- **Loss**: `WeightedBCE(pos_weight)` implemented with `tf.nn.weighted_cross_entropy_with_logits`.

## Task 5 — Training and evaluation

- `run_lstm(exp, arch, seed, imbalance="pos_weight", emb="glove")`. Everything is a hyper-parameter, so the same code also serves the bonus.
- 2 models × 3 seeds. For each run:
  - validation and test probabilities;
  - metrics @0.5 and with per-category thresholds (grid 0.05–0.95 optimised **on validation only**, then applied to test).
- Metrics (sklearn, `zero_division=0`):
  - macro precision, recall and F1 over the 5 categories;
  - per-category F1;
  - on validation and test;
  - **mean ± std (ddof=1) over the seeds**.
- Accuracy is not reported.
- Trivial reference: a predictor that always outputs 0 (and a stratified `DummyClassifier`) shows why accuracy is misleading and gives the floor of the macro-F1.
- Summary table (pandas → also LaTeX via `to_latex` for the report).
- The best model is chosen with the **validation macro-F1**.

## Task 6 — Transformers (HF Trainer, PyTorch)

- `nlpaueb/legal-bert-base-uncased`, input: de-PTB-ized text (steps 1–3 of Task 2a), **not** lemmatized.
- `tokenizer(..., truncation=True, max_length=256)`, `DataCollatorWithPadding`, float labels of size 5.
- `problem_type="multi_label_classification"`, `id2label` and `label2id`.
- Weighted loss passed with `Trainer(compute_loss_func=weighted_bce_torch(POS_WEIGHT))`: the same strategy as Task 2b, without subclassing `Trainer`. It requires transformers ≥ 5, which the notebook installs on Colab.
- `TrainingArguments`:
  - lr 2e-5, 4 epochs, batch 16/64, `weight_decay=0.01`, `warmup_steps=0.1` (in v5 a float is a ratio; `warmup_ratio` no longer exists), `fp16` on GPU;
  - `eval_strategy="epoch"` / `save_strategy="epoch"`, `load_best_model_at_end`, `metric_for_best_model="macro_f1"`, `save_total_limit=1`;
  - `report_to="wandb"`, `seed=seed`.
- 3 seeds. `trainer.predict` returns the validation and test logits, then thresholds and metrics are computed as in Task 5 with the **same functions**.
- Between seeds: `del model, trainer; gc.collect(); torch.cuda.empty_cache()`, and the intermediate checkpoints in `hf_runs/` are deleted.
- Weights saved in **fp16** with `save_pretrained`, ~220 MB. The stored probabilities are computed with the weights already rounded to fp16, so they are exactly reproducible from the shared checkpoint.
- Time estimate on a T4: about 6–10 minutes per seed.

## Bonus — Section 7 "Extensions" of the notebook

Each extension changes a single factor and reuses `run_lstm` / `run_transformer`, with 3 seeds and the same protocol as Task 5. The experiment names (`preds/<run>` folders, W&B groups) are given in brackets.

1. **7.1 Imbalance strategies**, on the best BiLSTM (`bilstm-stacked`):
   - `no-weighting`: plain BCE. At threshold 0.5 it is the model without mitigation; with tuned thresholds it is threshold tuning alone;
   - `full-ratio`: `pos_weight = N⁻/N⁺` (30–210), to check whether it is too aggressive, as Task 2b claims;
   - `oversampling`: plain BCE; each labelled clause is repeated `round(max_c √(N⁻_c/N⁺_c))` times, i.e. the same weight as Task 2b applied by duplication instead of in the loss.
2. **7.2 Law2Vec vs GloVe** (`bilstm-stacked-law2vec`):
   - download of `Law2Vec.100d.txt` from archive.org into `data/` (not versioned), with an MD5 check, and loading with `KeyedVectors.load_word2vec_format`;
   - same vocabulary and same ids as Task 3, only the matrix changes; lookup with the digits normalised to `D`;
   - validation/test-only tokens that Law2Vec cannot embed receive the `<UNK>` vector;
   - report: OOV of the two models (with and without digit normalisation), matrix rows by origin, `<UNK>` rate on validation/test.
3. **7.3 Learning-rate schedule** (`bilstm-stacked-<variant>`), on the best BiLSTM:
   - variants: `constant-clip`, `plateau-loss`, `plateau-f1`, `cosine`, `plateau-loss-clip`, `cosine-clip` (ReduceLROnPlateau ×0.5 with patience 2 and minimum 1e-5, CosineDecay from 1e-3 to 1e-5 over 20 epochs, `clipnorm = 1.0`);
   - `lr_schedule` and `clipnorm` parameters of `LSTMHyperparams`, handled by `run_lstm`;
   - the variants use patience 5 instead of 3. The control variant `constant-p5` (constant learning rate, patience 5) separates the two effects: `constant-p5` against the reference measures the patience, each schedule against `constant-p5` measures the schedule;
   - the constant learning rate is kept if no variant is significantly better.
4. **7.4 bert-base-uncased and roberta-base** (`bert-base`, `roberta-base`): same `run_transformer`, same hyper-parameters. bert-base changes only the pre-training data; RoBERTa is a stronger general-domain model (more data, no next-sentence prediction, case-sensitive BPE). Per-category deltas against LEGAL-BERT and comparison of the tokenizers (subwords per word, splits of legal terms). Covers the suggestions "general-domain transformer" and "other models from HuggingFace".
5. **7.5 Document context** (`legal-bert-context`):
   - input `[CLS] clause [SEP] end of the previous clause [SEP] beginning of the next clause [SEP]`, neighbours only from the same `document_ID` (the notebook checks that each document is a contiguous block of rows);
   - 48 words per neighbour, context cut to 128 tokens (`CFG.max_context_bert`);
   - the clause is encoded exactly as in Section 6: the context is tokenized separately and appended as a second segment. `truncation="only_second"` is not used because it fails on clauses that exceed 256 tokens on their own.
6. **7.6 Summary** of all the models and choice of the best one on the validation macro-F1.
7. **7.7 Paired bootstrap** on test (10,000 resamples, macro-F1 averaged over the 3 seeds, 95% CI and two-sided p-value, Bonferroni correction) for 16 comparisons: stacked vs baseline, the 3 imbalance strategies, Law2Vec vs GloVe, `constant-p5` vs reference, the 6 schedule variants vs `constant-p5`, LEGAL-BERT vs best BiLSTM, LEGAL-BERT vs bert-base, LEGAL-BERT vs roberta-base, context vs no context.

Estimated budget on Colab (T4) for the new runs:
- 33 LSTM runs (imbalance, Law2Vec and schedule with its control): a few minutes each, oversampling a bit longer;
- 6 bert-base and roberta-base runs: like LEGAL-BERT;
- 3 runs with context: about 2–3 times LEGAL-BERT, because the sequences are longer.

If Colab disconnects, training resumes from the missing runs.

## Tasks 7 and 8 — Error analysis and report (**AI not allowed: done by the students**)

Claude does **not** write code, text or analysis for these tasks. The hand-over to the students includes:
- `artifacts/preds/<run>/probs.npz` and `results.json` (thresholds, metrics, history) for every run, downloaded from Drive by Section 0;
- the tables of Tasks 5 and 6;
- the learning curves, available on W&B and in `results.json`.

In order of delivery, the students' tasks are:
1. Error analysis on the test set: per-category confusion matrices, PR curves, misclassified clauses, OOV, `CR`/`TER` confusion, multi-label.
2. Report of at most 2 pages with the course LaTeX template, including the link to the weights folder (gdown).

## Implementation order

1. Repository setup:
   - `.gitignore` with `data/`, `artifacts/weights/`, `artifacts-debug/`, `wandb/`, `*.h5`, `*.safetensors`, `.ipynb_checkpoints`;
   - `requirements.txt` and README skeleton.
2. Notebook, Section 0: config, `MODE`, gdown, W&B, seeds, GPU memory.
3. Tasks 1 and 2 (they run locally on CPU).
4. Task 3: vocabulary, embedding matrix, OOV report.
5. Tasks 4 and 5: Keras models, `MacroF1Callback`, `run_lstm`, `get_or_train` and `save_run`, tables.
6. Task 6: `run_transformer` and `WeightedLossTrainer`.
7. First full run on Colab in `MODE="train"`; the predictions stay on Drive.
8. Bonus 1→4.
9. Final clean-up of the notebook: no test cells, outputs re-generated in download mode.

## Verification

- **Local CPU smoke test**: flag `DEBUG_SUBSET=True`, using 500 training clauses, 1 epoch and 1 seed. It must:
  - run the whole notebook, BERT included on 64 examples;
  - write the artifacts in the expected format;
  - reload weights and vocabulary and reproduce the same probabilities (round trip of `save_run` and `load_run`).
- **Data checks**: the statistics table of Task 1 matches the assignment's table; no `-lrb-` token is left after cleaning; `assert` on shape (N,5) and dtype float32.
- **On Colab**: full run in `MODE="train"`. The runs must appear on W&B grouped by experiment, with learning curves and validation macro-F1 per epoch.
  - Expected values: BiLSTM ~40–55, LEGAL-BERT ~60–75 macro-F1.
- **gdown test**: in a new Colab runtime, `MODE="download"`. The notebook must run to the end **without training** and reproduce the tables exactly. This tests what the colleagues will see.
