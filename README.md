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
2. Scegli la modalità. Il default è `download`; per allenare, aggiungi in cima al notebook una cella temporanea `%env A1_MODE=train` (o modifica `MODE` nella cella di configurazione) e toglila prima di salvare:
   - `MODE = "download"`: scarica con gdown le predizioni salvate e riproduce tutte le tabelle **senza allenare niente**. È la modalità da usare per i colleghi. Con `FETCH_WEIGHTS = True` scarica anche i pesi dei modelli.
   - `MODE = "train"`: allena **solo i run che non esistono ancora** e carica ogni run nella cartella Drive condivisa appena finisce. Se Colab si disconnette, basta rilanciare il notebook.
3. Solo in modalità `train` servono:
   - un secret Colab `WANDB_API_KEY`, impostato dal pannello 🔑 "Secrets";
   - un account Google **editor** della cartella Drive condivisa. All'avvio il notebook chiede una volta l'autorizzazione e scrive direttamente nella cartella del link: niente mount e niente scorciatoie.

Se gdown fallisce con *"Too many users have viewed or downloaded this file recently"*, Google Drive ha raggiunto il limite di download: si riprova dopo qualche ora.

La sezione 7.2 scarica Law2Vec (186 MB) da archive.org, anche in modalità `download`: è la parte più lenta dell'esecuzione. archive.org è spesso lento o risponde con errori; il download riprende da dove si era interrotto (fino a 8 tentativi) e il file resta in `data/`, quindi sulla stessa macchina si scarica una volta sola.

Tempi indicativi su T4 in modalità `train`: pochi minuti per un run BiLSTM, circa 10 minuti per un run transformer, 2–3 volte tanto con il contesto del documento.

## Contenuto del notebook

| Sezione | Contenuto |
|---|---|
| 0 | Setup: configurazione, modalità, W&B, Drive |
| 1–3 | Corpus, cleaning, analisi delle etichette, GloVe e OOV |
| 4–5 | BiLSTM baseline e stacked, training e valutazione su 3 seed |
| 6 | LEGAL-BERT con HuggingFace `Trainer` |
| 7 | Estensioni (bonus): 7.1 strategie di imbalance, 7.2 Law2Vec, 7.3 schedule del learning rate, 7.4 `bert-base-uncased` e `roberta-base`, 7.5 contesto del documento, 7.6 riepilogo, 7.7 test di significatività |
| 8 | Error analysis |

In tutto sono 17 esperimenti × 3 seed = 51 run, ciascuno salvato in `artifacts/preds/<run>/` (e su Drive con i pesi).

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
