# ROADMAP — Assignment 1: Unfair Clause Detection

Questo file è il registro dell'avanzamento e va aggiornato **a ogni modifica** del progetto. Per ogni voce:
- **cosa** è stato fatto;
- **come** (file, funzioni, scelte);
- **cosa manca**.

Il piano di progetto (decisioni e motivazioni) è in [PLAN.md](PLAN.md); questo file tiene solo lo stato.

Legenda: ✅ fatto · 🔄 in corso · ⬜ da fare · ⏸ in pausa · 👤 a carico dello studente (AI vietata)

---

## Stato sintetico

| # | Task | Punti | Stato |
|---|---|---|---|
| 0 | Setup (config, MODE, Drive, W&B, seed) | — | ✅ |
| 1 | Corpus | 0.25 | ✅ |
| 2 | Cleaning e analisi delle etichette | 0.25 | ✅ |
| 3 | GloVe e OOV | 0.25 | ✅ |
| 4 | BiLSTM baseline e stacked | 0.25 | ✅ |
| 5 | Training e valutazione su 3 seed | 0.5 | ✅ |
| 6 | LEGAL-BERT (HF Trainer) | 0.5 | ✅ |
| Bonus | 7.1–7.7 Extensions (schedule del learning rate in 7.3), con commenti | bonus | ✅ |
| Bonus | RoBERTa (7.4) e variante di controllo `constant-p5` (7.3): codice pronto, 6 run da allenare, poi commenti | bonus | 🔄 |
| — | Esecuzione finale in `MODE="download"` e salvataggio degli output | — | ⬜ |
| — | Sync delle predizioni in git | — | ⏸ |
| — | Test in `MODE="download"` su un runtime nuovo | — | ✅ |
| 7 | Error analysis | 1.0 | 👤 ⬜ |
| 8 | Report PDF (max 2 pagine) | 1.0 | 👤 ⬜ |

---

## Fatto

### Setup della repo — 2026-12-01 (`99e0874`, `9d9cb53`)
- **Cosa**: è stata creata la struttura della repo.
- **Come**:
  - `.gitignore` esclude `data/`, `artifacts/weights/`, `artifacts-debug/`, `wandb/`, `hf_runs/` e i pesi;
  - [requirements.txt](requirements.txt) per l'uso locale su CPU;
  - [README.md](README.md) spiega come eseguire su Colab e dove trovare pesi e W&B;
  - [PLAN.md](PLAN.md) raccoglie le decisioni di progetto;
  - [artifacts/vocab/vocab.json](artifacts/vocab/vocab.json) è versionato.

### Sezione 0 — Setup
- **Cosa**: configurazione centrale e infrastruttura degli artifacts.
- **Come**:
  - `CFG`, 3 seed (42, 1337, 2024);
  - modalità e flag:
    - `MODE` = `download` (default) / `train`, impostabile con la variabile `A1_MODE`;
    - `DEBUG_SUBSET`, impostabile con `A1_DEBUG`;
    - `FETCH_WEIGHTS`;
  - `seed_everything`;
  - memory growth della GPU per TF;
  - W&B: team `ielofrancescogiuseppe-universit-di-bologna`, progetto `Assignment1_NLP`;
  - Drive: scrittura tramite le API di Google Drive, lettura con gdown;
  - un run è considerato completato se esiste `preds/<run>/results.json`.

### Task 1–3 — Corpus, cleaning, GloVe
- **Cosa**: caricamento degli split, pulizia del testo, analisi delle etichette, vocabolario, matrice degli embedding e report OOV.
- **Come**:
  - **Pulizia**:
    - pipeline regex: parentesi PTB, virgolette, clitici, numerazione, spazi;
    - lemmatizzazione WordNet con POS tagging:
      - la lemmatizzazione riporta ogni parola al lemma, cioè la forma di dizionario (`terminates` → `terminate`, `was` → `be`), e così riduce il vocabolario;
      - `WordNetLemmatizer` (NLTK) deve sapere la parte del discorso: senza di essa tratta tutto come un nome (`terminated` resta invariato, `us` diventa `u`);
      - `nltk.pos_tag` assegna i tag Penn Treebank, che `get_wordnet_key` converte in nome, verbo, aggettivo e avverbio;
      - si lemmatizzano solo queste 4 categorie: pronomi, modali (`may`, `shall`) e negazioni restano invariati perché portano segnale;
      - il tagging avviene prima di riattaccare i clitici, perché il tagger è addestrato su token PTB;
      - errore noto: `cookies` → `cooky`;
      - si applica solo al testo delle BiLSTM (`text_clean`); i transformer ricevono il testo non lemmatizzato;
    - nessuna stopword list;
    - `text_clean` va alle BiLSTM, `text_bert` ai transformer.
  - **Imbalance**: `pos_weight = sqrt(neg/pos)`, più soglie per categoria tunate sul validation.
  - **Vocabolario** (9.027 token): token del train ∪ token di val/test che GloVe sa rappresentare. Gli OOV ricevono la media delle parti se sono composti, altrimenti un vettore random sulla scala di GloVe; `<UNK>` è statico.
  - **OOV**:
    - 1,12% delle occorrenze del train;
    - `<UNK>` pari a 0,39% delle occorrenze sul validation e 0,57% sul test.

### Task 4–5 — BiLSTM
- **Cosa**: modelli baseline e stacked, 3 seed ciascuno.
- **Cos'è una BiLSTM**:
  - **LSTM** (*Long Short-Term Memory*, Hochreiter & Schmidhuber 1997): la memoria a breve termine delle RNN, cioè lo stato `h` che cambia a ogni token, resa capace di durare a lungo grazie alla cella `c`. È una rete ricorrente che legge la clausola un token alla volta e aggiorna uno stato nascosto `h`. Ha una cella di memoria `c` e 3 gate (forget, input, output), che evitano il vanishing gradient delle RNN semplici e le permettono di ricordare parole lontane;
  - **bidirezionale**: due LSTM indipendenti, una che legge in avanti e una all'indietro. I due stati finali si concatenano (128 + 128 = 256), così il vettore della frase contiene il contesto sinistro e quello destro;
  - **baseline**: `Embedding(9027×100, GloVe, congelato, mask_zero)` → `Bidirectional(LSTM(128))` → `Dense(5)`. Circa 236k parametri allenabili;
  - **stacked**: `Embedding` → `Bidirectional(LSTM(128, return_sequences=True))` → `Bidirectional(LSTM(128))` → `Dense(5)`. Il primo strato passa al secondo lo stato di ogni token, non solo l'ultimo. Circa 630k parametri allenabili;
  - **uscita**: 5 logit, uno per categoria, con sigmoide indipendente in inferenza (multi-label);
  - i layer sono fissati dalla traccia (FAQ); gli iperparametri sono liberi.
- **Ottimizzatore Adam** (*Adaptive Moment Estimation*):
  - per ogni peso tiene la media mobile dei gradienti `m` (momentum, β₁ = 0.9) e quella dei gradienti al quadrato `v` (β₂ = 0.999), con bias correction nei primi passi;
  - aggiornamento: `w ← w − lr · m̂ / (√v̂ + ε)`. Il passo effettivo è diverso per ogni peso: piccolo dove i gradienti sono grandi o instabili, più grande dove sono piccoli o rari;
  - il `lr` globale resta fisso (1e-3) a meno di uno scheduler. L'ablation ha provato cosine e plateau, senza miglioramenti significativi;
  - i transformer usano **AdamW** (Adam con weight decay disaccoppiato, 0.01) e uno schedule con warmup lineare del 10% e poi decadimento lineare a 0.
- **Come**:
  - Keras 3 con embedding GloVe 100d congelato;
  - `h=128`, dropout 0.2, Adam 1e-3, batch 64;
  - early stopping su val macro-F1 tramite `MacroF1Callback`;
  - `WeightedBCE(pos_weight)`.
- **Risultati** (macro-F1 con soglie tunate, test): baseline 55.9 ± 1.0, stacked 56.6 ± 3.5. Il migliore sul validation è lo stacked.

### Task 6 — LEGAL-BERT
- **Cosa**: `nlpaueb/legal-bert-base-uncased`, 3 seed.
- **Come**:
  - HF `Trainer` con `compute_loss_func=weighted_bce_torch` e `max_length=256`;
  - learning rate 2e-5, 4 epoche, warmup del 10% seguito da decadimento lineare, fp16;
  - pesi salvati in fp16 safetensors.
- **Risultati**: test 70.1 ± 1.7 (soglie tunate), 72.3 ± 1.5 a soglia 0.5.

### Extensions (bonus) — 2026-12-01, 2026-12-03, 2026-12-09 (`0e69425`, `6cb77b8`, riorganizzazione del 09/12)
Risultati in macro-F1 sul test con soglie tunate; tutti i confronti hanno un commento ("Comments.") nel notebook.
- **7.1 Strategie di imbalance**:
  - `no-weighting` 61.6, `full-ratio` 43.6 e `oversampling` 58.8, contro 56.6 del √ratio;
  - `full-ratio` è significativamente peggiore; il √ratio non dà un vantaggio misurabile sul solo threshold tuning.
- **7.2 Law2Vec vs GloVe**: 55.8 contro 56.6, differenza non significativa. Law2Vec copre peggio il vocabolario (3.1% dei token del train mancanti contro 1.1%). Il download di Law2Vec riprende da dove si era interrotto e ha il controllo MD5.
- **7.3 Schedule del learning rate** (BiLSTM stacked), spostato dalla sezione 5 il 09/12:
  - varianti: constant-clip, plateau-loss, plateau-f1, cosine, plateau-loss-clip, cosine-clip (pazienza 5 contro 3 del riferimento, dichiarato nel notebook);
  - la migliore sul validation è cosine (60.2 contro 58.3), ma nessuna differenza è significativa: si tiene il learning rate costante.
- **7.4 bert-base-uncased**: 71.0 contro 70.1 di LEGAL-BERT, differenza non significativa.
- **7.5 Contesto del documento**: 73.1 ± 0.5. Rispetto a LEGAL-BERT +2.9, con p = 0.053, quindi non significativo; sul validation nessun guadagno.
- **7.6 Riepilogo** di tutti i modelli: il migliore sul validation è LEGAL-BERT (68.5).
- **7.7 Paired bootstrap**:
  - 10.000 ricampionamenti, correzione di Bonferroni su 14 confronti (soglia 0.0036), compresi i 6 dello schedule;
  - significativi solo LEGAL-BERT vs BiLSTM (+13.5) e stacked vs `full-ratio` (+13.0).

### Riorganizzazione della sezione 7 — 2026-12-09
- **Cosa**: la sezione 7 è stata riordinata e completata; nessun run nuovo, nessun risultato cambiato.
- **Come**:
  - l'ablation sullo schedule (prima in fondo alla sezione 5) è diventata la 7.3; i suoi run hanno gli stessi nomi, quindi vengono ricaricati da Drive;
  - la cella isolata con il suo bootstrap è stata eliminata: i 6 confronti sono ora nella tabella della 7.7;
  - numerazione: bert-base 7.3 → 7.4, contesto 7.4 → 7.5, riepilogo 7.5 → 7.6, bootstrap 7.6 → 7.7;
  - aggiunte le celle "Comments." sotto i risultati di ogni estensione;
  - indice del notebook, tabella introduttiva della sezione 7, testo del Task 2b e del Task 4 allineati;
  - default di `MODE` impostato davvero a `"download"` nel notebook versionato.
- **Cosa manca**: le celle nuove o modificate (risultati della 7.3, 7.6, 7.7) non hanno output finché il notebook non viene rieseguito.

### Preparazione di RoBERTa e della variante di controllo — 2026-12-09
- **Cosa**: codice per coprire il quinto suggerimento dei bonus ("altri modelli HuggingFace") e per togliere il confronto sbilanciato sulla pazienza nella 7.3.
- **Come**:
  - 7.4: `roberta-base` aggiunto a `GENERAL_TRANSFORMERS`, accanto a `bert-base-uncased`; testo con la tabella dei tre modelli; confronto dei tokenizer con lo spazio iniziale (come dentro una frase);
  - 7.3: variante `constant-p5` (learning rate costante, pazienza 5); le differenze della tabella sono calcolate da `constant-p5`;
  - 7.7: 16 confronti (`constant-p5` vs riferimento, i 6 schedule vs `constant-p5`, LEGAL-BERT vs roberta-base); la soglia di Bonferroni nel testo non è più un numero fisso;
  - tabella introduttiva della sezione 7 con la colonna del suggerimento della traccia coperto da ogni estensione;
  - righe di codice oltre i 120 caratteri spezzate (sezioni 2, 3, 5, 6), senza cambiare il comportamento;
  - README: default `download`, contenuto del notebook, 51 run, avviso sul download di Law2Vec.
- **Cosa manca**: allenare i 6 run nuovi; poi aggiornare i commenti di 7.3, 7.4, 7.6 e 7.7, che oggi non tengono conto di RoBERTa e del controllo.

### Test "da collega" in `MODE="download"` — 2026-12-03
- **Cosa**: il notebook gira fino in fondo in modalità download, senza training.
- **Come**:
  - runtime Colab nuovo, con il default `MODE="download"` (cambiato lo stesso giorno);
  - predizioni e vocabolario scaricati da Drive con gdown;
  - esito riferito dallo studente: "funziona tutto".
- **Cosa manca**:
  - gli output di questa esecuzione sono rimasti su Colab: il notebook in locale ha ancora quelli del training;
  - `artifacts/preds/` in locale è ancora vuota (vedi "Sync delle predizioni in git").

---

## Da fare

### ⬜ Training dei 6 run nuovi su Colab
- **Cosa**: `roberta-base` (3 seed) e `bilstm-stacked-constant-p5` (3 seed); gli altri 45 run vengono ricaricati da Drive.
- **Come**: runtime T4, cella temporanea in cima `%env A1_MODE=train`, poi *Esegui tutto*. Servono il secret `WANDB_API_KEY` (team W&B) e l'accesso da editor alla cartella Drive. Togliere la cella prima di salvare.

### ⬜ Aggiornare i commenti dopo il training
- Commenti di 7.3 (effetto della pazienza e degli schedule a parità di pazienza), 7.4 (RoBERTa), 7.6 e 7.7 con i numeri nuovi; PLAN e ROADMAP.

### ⏸ Sync delle predizioni in git (in pausa)
- **Perché**: `artifacts/preds/` è vuota in locale e non è versionata, quindi chi clona la repo non ha i dati per l'error analysis.
- **Come**:
  1. Eseguire la sezione 0 in locale con `A1_MODE=download`: `fetch_artifacts()` scarica `preds/` da Drive.
  2. Fare commit di `artifacts/preds/`.

### ⬜ Esecuzione finale del notebook
- Rieseguire tutto il notebook su Colab in `MODE="download"` (il default): rigenera gli output, comprese le celle della sezione 7 che oggi ne sono prive.
- Sostituire il notebook locale con quello eseguito: File → Download .ipynb, poi commit.

### 👤 Task 7 — Error analysis (AI vietata)
- **Materiale disponibile**:
  - `artifacts/preds/<run>/probs.npz` e `results.json` (soglie, metriche, history);
  - tabelle dei Task 5 e 6;
  - learning curve su W&B.
- **Contenuto previsto**:
  - matrici di confusione per categoria e curve PR;
  - clausole classificate male;
  - effetto degli OOV;
  - confusione tra `CR` e `TER`;
  - casi multi-label;
  - perché `no-weighting` va meglio sul test.

### 👤 Task 8 — Report PDF (AI vietata)
- **Template**: `nlp-course-material/2024-2025/report_LaTeX_template.zip`, da mettere in `report/`.
- **Vincoli**: al massimo 2 pagine, con il link alla cartella Drive dei pesi.

---

## Registro delle modifiche

| Data | Commit | Modifica |
|---|---|---|
| 2026-12-01 | `99e0874` | Primo commit: traccia del professore |
| 2026-12-01 | `9d9cb53` | Notebook della soluzione, PLAN, README, vocabolario |
| 2026-12-01 | `2c1e5c9` | Notebook eseguito (Task 1–6) |
| 2026-12-01 | `0e69425` | Sezione Extensions 7.1–7.6, aggiornamento del PLAN |
| 2026-12-03 | `6cb77b8` | Ablation sullo schedule del learning rate, bootstrap, download di Law2Vec che riprende |
| 2026-12-03 | — | Creato ROADMAP.md |
| 2026-12-03 | — | Default di `MODE` da `"train"` a `"download"` nella cella di configurazione |
| 2026-12-03 | — | ROADMAP: spiegazione della lemmatizzazione WordNet con POS tagging |
| 2026-12-03 | — | ROADMAP: spiegazione delle BiLSTM (LSTM, bidirezionale, architetture baseline e stacked) |
| 2026-12-03 | — | ROADMAP: significato della sigla LSTM |
| 2026-12-03 | — | ROADMAP: funzionamento di Adam e AdamW, learning rate adattivo rispetto agli scheduler |
| 2026-12-03 | — | Test in `MODE="download"` su Colab superato (riferito dallo studente) |
| 2026-12-09 | — | Sezione 7 riorganizzata: schedule del LR in 7.3, bootstrap unico in 7.7 (14 confronti), commenti a tutte le estensioni |
| 2026-12-09 | — | Default di `MODE` a `"download"` nel notebook versionato; PLAN.md allineato |
| 2026-12-09 | — | RoBERTa (7.4) e variante di controllo `constant-p5` (7.3) aggiunti al codice, 16 confronti nel bootstrap; colonna dei suggerimenti nella 7.0 |
| 2026-12-09 | — | README aggiornato (default `download`, contenuto, Law2Vec); righe di codice lunghe spezzate |
