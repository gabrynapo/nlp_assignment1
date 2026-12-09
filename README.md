# NLP Assignment 1 — Unfair Clause Detection (ToS-100)

**Multi-label** classification of Terms of Service clauses into 5 unfairness categories
(`A`, `CH`, `CR`, `LTD`, `TER`) with:
- a BiLSTM and a stacked BiLSTM on GloVe embeddings (Keras);
- LEGAL-BERT fine-tuned with the HuggingFace `Trainer` (PyTorch).

The full work plan is in [PLAN.md](PLAN.md). The progress log (what is done, how, what is missing) is in [ROADMAP.md](ROADMAP.md).

## Links

| What | Link |
|---|---|
| Weights and artifacts (Google Drive folder, downloaded with gdown) | https://drive.google.com/drive/folders/1uTaigySbBi1EItQV4d-wyDc04Hiay4fb |
| Weights & Biases project | https://wandb.ai/ielofrancescogiuseppe-universit-di-bologna/Assignment1_NLP |
| ToS-100 dataset (Zenodo) | https://doi.org/10.5281/zenodo.22691656 |

## Running on Google Colab

1. Open `Assignment1_solution.ipynb` in Colab and select a **T4 GPU** runtime.
2. Choose the run mode. The default is `download`; to train, add a temporary first cell `%env A1_MODE=train` (or change `MODE` in the configuration cell) and remove it before saving:
   - `MODE = "download"`: downloads the stored predictions with gdown and reproduces every table **without training anything**. This is the mode for colleagues and reviewers. With `FETCH_WEIGHTS = True` it also downloads the model weights.
   - `MODE = "train"`: trains **only the runs that do not exist yet** and uploads each run to the shared Drive folder as soon as it finishes. If Colab disconnects, simply run the notebook again.
3. Only `train` mode requires:
   - a Colab secret `WANDB_API_KEY`, set from the 🔑 "Secrets" panel with notebook access enabled;
   - a Google account with **editor** access to the shared Drive folder. At start-up the notebook asks for authorization once and writes directly into the linked folder: no mount and no shortcuts.

If gdown fails with *"Too many users have viewed or downloaded this file recently"*, the Google Drive download quota is exhausted: retry after a few hours. If it fails with *"Cannot retrieve the public link of the file"* on a file that downloads fine from the browser, Google is throttling the Colab machine: disconnect and delete the runtime, then run the notebook again.

Section 7.2 downloads Law2Vec (186 MB) from archive.org, in `download` mode too: it is the slowest part of a run. archive.org is often slow or returns errors; the download resumes where it stopped (up to 8 attempts) and the file is kept in `data/`, so on the same machine it is downloaded only once.

Indicative times on a T4 in `train` mode: a few minutes per BiLSTM run, about 10 minutes per transformer run, 2–3 times as long with the document context.

## Notebook contents

| Section | Content |
|---|---|
| 0 | Setup: configuration, run mode, W&B, Drive |
| 1–3 | Corpus, cleaning, label analysis, GloVe and OOV |
| 4–5 | Baseline and stacked BiLSTM, training and evaluation over 3 seeds |
| 6 | LEGAL-BERT with the HuggingFace `Trainer` |
| 7 | Extensions (bonus): 7.1 imbalance strategies, 7.2 Law2Vec, 7.3 learning-rate schedule, 7.4 `bert-base-uncased` and `roberta-base`, 7.5 document context, 7.6 summary, 7.7 significance tests |
| 8 | Error analysis |

In total there are 17 experiments × 3 seeds = 51 runs, each stored in `artifacts/preds/<run>/` (and on Drive together with its weights).

## Artifacts: Drive and git

- `artifacts/vocab/` and `artifacts/preds/` (vocabulary, probabilities, thresholds, metrics) are **versioned in git**: anyone who clones the repository gets all the results straight away.
- `artifacts/weights/` is kept **on Drive only**, because the BERT checkpoints exceed GitHub's 100 MB file limit.

After a training run on Colab, the results are synchronised into git:

```powershell
$env:A1_MODE = "download"
.venv\Scripts\jupyter nbconvert --to notebook --execute Assignment1_solution.ipynb --output-dir $env:TEMP
git add artifacts
git commit -m "Add results of the new training runs"
```

Running Section 0 of the notebook, which downloads the new predictions from Drive, is enough: opening the notebook and running only that section is equivalent to the command above.

## Local environment (CPU)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Locally, the preprocessing, the analysis and the evaluation run comfortably in `download` mode. Fine-tuning LEGAL-BERT on a CPU is not practical.

## Structure

```
├── PLAN.md                      # project plan
├── ROADMAP.md                   # progress log, updated at every change
├── Assignment1_solution.ipynb   # solution (the only code deliverable)
├── Assignment1-2627.ipynb       # assignment text
├── requirements.txt
├── data/                        # ToS-100 CSV files (downloaded by the notebook, not versioned)
├── artifacts/                   # vocab/ and preds/ in git, weights/ on Drive only
└── report/                      # PDF report
```
