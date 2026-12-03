# NLP Assignment 1 — Unfair Clause Detection (ToS-100)

Classificazione **multi-label** di clausole di Terms of Service in 5 categorie di
vessatorietà (`A`, `CH`, `CR`, `LTD`, `TER`) con:
- BiLSTM e BiLSTM stacked su embedding GloVe (Keras);
- LEGAL-BERT fine-tunato con HuggingFace `Trainer` (PyTorch).

Il piano di lavoro completo è in [PLAN.md](PLAN.md). Lo stato di avanzamento (cosa è fatto, come, cosa manca) è in [ROADMAP.md](ROADMAP.md).

## Link

| Cosa | Link |
|---|---|
| Pesi e artifacts (cartella Google Drive, scaricata con gdown) | https://drive.google.com/drive/folders/1uTaigySbBi1EItQV4d-wyDc04Hiay4fb |
| Progetto Weights & Biases | https://wandb.ai/ielofrancescogiuseppe-universit-di-bologna/Assignment1_NLP |
| Dataset ToS-100 (Zenodo) | https://doi.org/10.5281/zenodo.22691656 |

## Eseguire su Google Colab

1. Apri `Assignment1_solution.ipynb` in Colab e seleziona un runtime con **GPU T4**.
2. Nella cella di configurazione scegli la modalità:
   - `MODE = "download"`: scarica con gdown le predizioni salvate e riproduce tutte le tabelle **senza allenare niente**. È la modalità da usare per i colleghi. Con `FETCH_WEIGHTS = True` scarica anche i pesi dei modelli.
   - `MODE = "train"`: allena **solo i run che non esistono ancora** e carica ogni run nella cartella Drive condivisa appena finisce. Se Colab si disconnette, basta rilanciare il notebook.
3. Solo in modalità `train` servono:
   - un secret Colab `WANDB_API_KEY`, impostato dal pannello 🔑 "Secrets";
   - un account Google **editor** della cartella Drive condivisa. All'avvio il notebook chiede una volta l'autorizzazione e scrive direttamente nella cartella del link: niente mount e niente scorciatoie.

Se gdown fallisce con *"Too many users have viewed or downloaded this file recently"*, Google Drive ha raggiunto il limite di download: si riprova dopo qualche ora.

## Artifacts: Drive e git

- `artifacts/vocab/` e `artifacts/preds/` (vocabolario, probabilità, soglie, metriche) sono **versionati in git**: chi clona la repo ha subito tutti i risultati.
- `artifacts/weights/` sta **solo su Drive**, perché i checkpoint BERT superano il limite di 100 MB per file di GitHub.

Dopo un training su Colab si sincronizzano i risultati in git:

```powershell
$env:A1_MODE = "download"
.venv\Scripts\jupyter nbconvert --to notebook --execute Assignment1_solution.ipynb --output-dir $env:TEMP
git add artifacts
git commit -m "Add results of the new training runs"
```

Basta eseguire la sezione 0 del notebook, che scarica da Drive le predizioni nuove. Aprire il notebook ed eseguire solo quella sezione equivale al comando sopra.

## Ambiente locale (CPU)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

In locale si possono eseguire comodamente il preprocessing, l'analisi e la valutazione in modalità `download`. Il training di LEGAL-BERT su CPU non è praticabile.

## Struttura

```
├── PLAN.md                      # piano del progetto
├── ROADMAP.md                   # stato di avanzamento, aggiornato a ogni modifica
├── Assignment1_solution.ipynb   # soluzione (unico deliverable di codice)
├── Assignment1-2627.ipynb       # traccia dell'assignment
├── requirements.txt
├── data/                        # CSV ToS-100 (scaricati dal notebook, non versionati)
├── artifacts/                   # vocab/ e preds/ in git, weights/ solo su Drive
└── report/                      # report PDF
```
