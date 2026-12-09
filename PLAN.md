# PLAN.md — Assignment 1: Unfair Clause Detection (ToS-100)

## Context

L'assignment ([Assignment1-2627.ipynb](Assignment1-2627.ipynb)) chiede la classificazione **multi-label** (5 etichette: `A`, `CH`, `CR`, `LTD`, `TER`) di clausole di Terms of Service. Il corpus è molto sbilanciato: il 92,3% delle clausole non ha nessuna etichetta. I task sono:

1. Corpus (0.25)
2. Cleaning e analisi delle etichette (0.25)
3. GloVe e gestione degli OOV (0.25)
4. BiLSTM e BiLSTM stacked (0.25)
5. Training e valutazione su ≥3 seed (0.5)
6. LEGAL-BERT con HF `Trainer` (0.5)
7. Error analysis (1.0, **AI vietata**)
8. Report PDF (1.0, **AI vietata**)

Ci sono poi dei bonus, e sono stati scelti tutti e quattro.

Vincoli e scelte già decise:
- **Compute**: Google Colab con GPU T4. Su questo PC non c'è una GPU.
- **BiLSTM**: Keras/TensorFlow (`tf.keras`). LEGAL-BERT usa HF `Trainer`, cioè PyTorch.
- **Pesi**: si condividono con i colleghi tramite **gdown** da una cartella Google Drive, così nessuno deve ritrainare.
- **Tracking**: **Weights & Biases** per seguire sia il run corrente sia quelli precedenti.
- **Bonus**: `bert-base-uncased`, confronto delle strategie di imbalance, Law2Vec vs GloVe, contesto del documento.

Stato della repo:
- I dati sono già in `data/{train,validation,test}.csv` (colonne `document_ID, document, text, A, CH, CR, LTD, TER`).
- Lunghezza delle clausole in token: p50≈26, p95≈75, p99≈130, max 353.
- La `.venv` locale è vuota (Python 3.12). Il remote è `github.com/gabrynapo/nlp_assignment1`.

## Riferimenti del corso da riusare (adattati, non copiati alla cieca)

| Cosa | Dove | Nota |
|---|---|---|
| Pipeline di cleaning `reduce(lambda t,f: f(t), PIPELINE, text)` | `NLP26-notebooks/nlp-2026-main/NLP2603-DataPreprocessing.ipynb` (cells 29-33) | **Senza** `remove_stopwords` e senza `GOOD_SYMBOLS_RE` così com'è, perché toglierebbe `$ ( '` |
| Lemmatizzazione `WordNetLemmatizer` + `pos_tag` → `get_wordnet_key` | NLP2603 (cell 24) | `nltk.download('wordnet','averaged_perceptron_tagger_eng','omw-1.4')` |
| `build_vocabulary`, `evaluate_vocabulary` | NLP2603 (cells 37-39) | Indici da spostare di 1: PAD=0, UNK=1 |
| `load_embedding_model` (`gensim.downloader` `glove-wiki-gigaword-{d}`), `check_OOV_terms`, `build_embedding_matrix` (uniform ±0.05, `default_rng`) | `NLP2605-Embeddings.ipynb` (cells 65, 83-86) | Vanno aggiunte le righe PAD (zeri) e UNK (statica) |
| Setup multi-label HF: `Dataset.from_dict` con label float, `DataCollatorWithPadding`, `problem_type='multi_label_classification'`, `compute_metrics` con sigmoide, `TrainingArguments` | `nlp-course-material/2026-2027/Tutorial/tutorial-2627.ipynb` (cells 25-65) | Pulizia della memoria tra un seed e l'altro (cell 68). Su LEGAL-BERT **niente** lemmatizzazione (cell 38) |
| Plot `ConfusionMatrixDisplay` / `PrecisionRecallDisplay`, media ± std con `ddof=1`, paired bootstrap | `NLP2604-LinearClassifiers.ipynb` (cells 25-74) | Il bootstrap è materiale per il bonus |
| Template LaTeX del report | `nlp-course-material/2024-2025/report_LaTeX_template.zip` | |

Slide (pagine del PDF) da citare nelle giustificazioni:
- `NLP_course_slides_2026-02.pdf`:
  - p20-21: clitici come problema di tokenizzazione;
  - p41: il lowercasing va argomentato;
  - p42-43: lemmatizzazione.
- `-04`:
  - p21: le stopword non migliorano necessariamente le prestazioni;
  - p36: niente accuracy con classi sbilanciate;
  - p37: multi-label = un classificatore binario per classe;
  - p38: macro rispetto a micro;
  - p40-41: test di significatività.
- `-06`:
  - p7: embedding pre-addestrati con gensim;
  - p39: OOV e subword.
- `-10`:
  - p15: BERT ha un contesto di 512 token;
  - p26: testa sul [CLS], fine-tuning.

Il deck sulle RNN (07) manca: i dettagli BiLSTM (stacking, masking, dropout) seguono le pratiche standard di Keras.

## Struttura della repo (target)

```
Assignment 1/
├── PLAN.md
├── README.md                    # come eseguire su Colab, link pesi, link W&B
├── Assignment1_solution.ipynb   # UNICO deliverable di codice (self-contained)
├── Assignment1-2627.ipynb       # traccia del prof (non modificata)
├── requirements.txt             # uso locale CPU: pandas nltk gensim>=4.4 scikit-learn tensorflow torch transformers datasets accelerate wandb gdown matplotlib seaborn
├── data/                        # ignorata da git, scaricata da Zenodo se manca
├── artifacts/                   # rispecchia la cartella Drive condivisa
│   ├── vocab/                   #   vocab.json                                   (in git)
│   ├── preds/<run_name>/        #   probs.npz (val/test), results.json (config, history, soglie, metriche) (in git)
│   └── weights/<run_name>/      #   Keras: model.weights.h5 | HF: config.json + model.safetensors (solo Drive)
└── report/                      # LaTeX del report (scritto dallo studente)
```

Il notebook è **unico e self-contained**: è quello che si consegna e deve funzionare su Colab senza clonare moduli esterni. Ogni sezione usa funzioni con docstring brevi, e in fondo non restano celle temporanee o commentate.

## Sezione 0 — Setup (prima cella del notebook)

- **Config centrale**:
  - `SEEDS = [42, 1337, 2024]`, `LABELS = ['A','CH','CR','LTD','TER']`, `MAX_LEN_LSTM = 128`, `MAX_LEN_BERT = 256`.
  - `CFG.wandb_project = "Assignment1_NLP"`, `CFG.wandb_entity = "ielofrancescogiuseppe-universit-di-bologna"` (team W&B condiviso).
  - `CFG.drive_folder_url` = https://drive.google.com/drive/folders/1uTaigySbBi1EItQV4d-wyDc04Hiay4fb
- **Flag `MODE`**:
  - `"download"` (default per chi riceve il notebook): `gdown` scarica predizioni e vocabolario mancanti (i pesi solo con `FETCH_WEIGHTS=True`) e salta tutti i training.
  - `"train"`: allena **solo i run che mancano**. Così si riprende senza problemi dopo una disconnessione di Colab.
- **Install** su Colab: `pip install -q "gensim>=4.4" gdown wandb` (la 4.4 serve per numpy 2). TF, torch e transformers ci sono già.
- **GPU condivisa tra TF e torch**: `tf.config.experimental.set_memory_growth(gpu, True)` subito dopo l'import di TF, altrimenti TF si prende tutta la VRAM e LEGAL-BERT va in OOM.
- **Seed**: `seed_everything(seed)` chiama `keras.utils.set_random_seed` e `transformers.set_seed`.
- **W&B**: `wandb.login(key=userdata.get('WANDB_API_KEY'))` usando i secret di Colab. In modalità `download` invece `WANDB_MODE=disabled`.
- **Drive in scrittura** (solo `train` su Colab): niente `drive.mount` e niente scorciatoie. Il notebook scrive nella cartella del link tramite le API di Google Drive (`google.colab.auth` + `googleapiclient`). Autorizzazione e controllo del permesso di scrittura (`capabilities.canAddChildren`) si fanno all'avvio. La cartella deve essere condivisa come "chiunque abbia il link" e l'account che allena deve esserne editor.

### Workflow artifacts (Drive + git)

1. Tutti gli artifacts stanno in `artifacts/` in locale (su Colab `/content/artifacts`), con la stessa struttura della cartella Drive.
2. `save_run(run_name, ...)` scrive pesi, probabilità su val e test, soglie, metriche e history. Poi `push_to_drive(...)` carica su Drive le cartelle `weights/<run>` e `preds/<run>`.
3. Un run è **completato** quando esiste `preds/<run>/results.json`. All'avvio `fetch_artifacts()` scarica da Drive predizioni e vocabolario mancanti, quindi in `MODE="train"` un runtime nuovo salta i run già fatti e riparte da quelli che mancano.
4. **Git**: `artifacts/vocab/` e `artifacts/preds/` sono versionati (pochi MB), `artifacts/weights/` no (i checkpoint BERT superano il limite di 100 MB per file di GitHub).
   - **Sync dopo il training**: in locale si esegue la sezione 0 in `MODE="download"`, che scarica le predizioni nuove, poi si fa commit di `artifacts/`.
   - Chi clona la repo ha subito tabelle ed error analysis. I pesi si scaricano con `FETCH_WEIGHTS=True` solo se servono.
5. Limiti di gdown e Drive:
   - una sottocartella per run;
   - i file grandi fanno comparire l'avviso antivirus di Drive, che gdown gestisce;
   - i modelli HF si salvano in **fp16 safetensors** (~220 MB l'uno) per stare nei 15 GB di Drive con 9 run BERT.
   - Se Drive va in rate limit ("too many downloads"), basta ripetere più tardi. Il README lo segnala.
6. Si salva solo `vocab.json`, non la matrice degli embedding. Il mapping token→id deve essere **identico** a quello del training, mentre la matrice non serve per l'inferenza perché è dentro i pesi.
7. Gli artifacts di `DEBUG_SUBSET` vanno in `artifacts-debug/` (ignorata da git) e non vengono mai sincronizzati con Drive.

### Tracking W&B

- Un run W&B per ogni (modello × seed):
  - `wandb.init(project, entity, group=<esperimento>, name=f"{exp}-s{seed}", config=hparams)`;
  - gruppi: `bilstm-baseline`, `bilstm-stacked`, `legalbert`, `bertbase`, `imb-*`, `law2vec`, `legalbert-ctx`.
- **Keras**: callback `wandb.integration.keras.WandbMetricsLogger`, più un callback custom `MacroF1Callback` che a ogni epoca calcola su validation macro-F1 e F1 per categoria, li logga e li usa per early stopping e restore dei pesi migliori.
- **HF**: `report_to="wandb"`, `run_name=...`, `logging_steps=50`.
- **A fine run**: `wandb.summary` riceve le metriche finali (val e test, @0.5 e con soglie tunate) e le soglie. Così la UI di W&B confronta il run corrente con i precedenti nello stesso gruppo e mostra media e deviazione per gruppo.
- Le learning curve per il report si leggono dalla `history` salvata in `results.json` (funziona anche in modalità download) oppure con `wandb.Api()`.

## Task 1 — Corpus

- `load_split(name)`: se il CSV non è in `data/`, viene scaricato da Zenodo (DOI 10.5281/zenodo.22691656, endpoint API record → file) e salvato lì.
- Si tengono solo `document_ID, text, A, CH, CR, LTD, TER`. Le colonne `*_targets` e `document` vengono tolte, e le eventuali righe vuote vanno controllate.
- Target `y = df[LABELS].to_numpy(np.float32)` con shape (N, 5).
- Tabella di statistiche per split: numero di clausole, positivi per categoria, clausole con 0/1/2+ etichette. Va verificata contro la tabella della traccia (15837 / 2548 / 2032).
- **Non** si risplitta niente.

## Task 2a — Cleaning (per GloVe/BiLSTM; LEGAL-BERT riceve testo solo de-PTB-izzato)

Pipeline di funzioni regex in sequenza (pattern NLP2603):
1. `restore_brackets`: `-lrb-`→`(`, `-rrb-`→`)`, `-lsb-`/`-rsb-`→`[` `]`, `-lcb-`/`-rcb-`→`{` `}`.
2. `normalize_quotes`: ``` `` ```, `''`, `` ` `` → `"` o `'`.
3. `reattach_clitics`: `\s+('s|'re|'ve|'ll|'d|'m|n't)\b` → attaccato alla parola precedente.
4. `remove_numbering`: all'inizio della clausola `^\s*(\d+(\.\d+)*\.?|[a-z]\s?\)|\(?[ivx]+\)|[-•*])\s+`.
5. `normalize_whitespace` e rimozione dei caratteri rari. `$ % ( ) ' -` restano.
6. `lemmatize` con WordNet e POS tagging.

Decisioni da motivare nel notebook:
- **Nessuna stopword list**: modali (`may`, `shall`, `will`), negazioni (`not`, `n't`) e pronomi (`we`, `you`) portano il segnale.
- La lemmatizzazione **non** tocca i modali.
- Per GloVe la tokenizzazione finale ri-separa i clitici (`do n't` → `do`, `n't` sono token GloVe validi): si confronta l'OOV rate con e senza riattacco e si sceglie la variante con meno OOV.

Niente cache: la pulizia di tutto il corpus richiede ~18 s. Si mostrano 5 esempi prima/dopo, uno per tipo di artefatto.

Colonne prodotte:
- `text_clean` (passi 1–6 più il riattacco dei clitici): va alle BiLSTM.
- `text_bert` (parentesi, virgolette, numerazione, spazi, clitici; né lemmatizzazione né rimozione di simboli): va ai transformer.

Implementazione: la lemmatizzazione tocca solo nomi, verbi, aggettivi e avverbi, così evita `us` → `u`. Avviene prima del riattacco dei clitici, perché il POS tagger è addestrato su token PTB.

## Task 2b — Analisi delle etichette

- Positive rate per categoria sul train.
- Matrice 5×5 di co-occorrenza (heatmap), commentata. Coppie attese: `CR`–`TER` e `CH`–`TER`.
- **Strategia principale scelta: `pos_weight` nella BCE** con `pos_weight_c = neg_c/pos_c`, ammorbidito con la radice quadrata perché `A` arriva a ~210 e renderebbe il training instabile. Si aggiungono **soglie per categoria tunate sul validation**.
  - Motivazione: non duplica dati (l'oversampling sovra-adatta le 75 clausole `A`), è uguale per BiLSTM e BERT e mantiene la calibrazione relativa.
  - Il bonus confronta questa scelta con le alternative.

## Task 3 — Encoding testuale (GloVe)

- GloVe `glove-wiki-gigaword-100` tramite `gensim.downloader`. 100d così il confronto con Law2Vec è alla pari; si può provare 300d come iperparametro.
- Vocabolario = **unione dei token del train con GloVe**, ristretta ai token che compaiono nel corpus:
  - `PAD=0`, `UNK=1`, poi **tutti** i token del train (dal più frequente);
  - poi i token di val/test che GloVe sa rappresentare, direttamente o per composizione;
  - in tutto 9.027 token.
- Token assenti da GloVe:
  - **composti**: se il token si scompone in clitico, `-` o `/` e tutte le parti sono in GloVe, il vettore è la media delle parti (`don't` → `do` + `n't`, `non-infringement`). Sono 725 righe.
  - **random**: tutti gli altri ricevono un vettore normale con media e deviazione standard di GloVe per dimensione, quindi sulla stessa scala dei vettori pre-addestrati. Sono 917 righe.
- `<UNK>`: vettore **statico**, la media dei vettori GloVe del vocabolario. `<UNK>` e i token presenti solo in val/test non compaiono mai negli input di train, quindi non ricevono gradiente nemmeno con embedding trainable.
- `vocab.json` va negli artifacts. Se il vocabolario ricostruito è diverso da quello salvato, il notebook si ferma.
- Risultati del report OOV:
  - **train rispetto a GloVe**: 18,5% dei tipi, ma solo 1,12% delle occorrenze.
  - **`<UNK>` in validation e test**: 0,39% e 0,57% delle occorrenze. Senza unione con GloVe sarebbero 2,39% e 2,16%.
  - Gli OOV sono soprattutto nomi di servizi, lessico legale, email e URL.
  - C'è un artefatto della lemmatizzazione WordNet: `cookies` → `cooky`.
- Encoding con padding/troncamento **a destra** a `MAX_LEN_LSTM=128` (~99% delle clausole). Il padding a destra serve al kernel cuDNN con mask.

## Task 4 — Modelli (Keras)

- **Embedding**: in Keras 3 (Colab) l'argomento `weights=[...]` dello snippet della traccia non esiste più. Si usa `Embedding(vocab_size, d, embeddings_initializer=keras.initializers.Constant(E), mask_zero=True, trainable=cfg.trainable_emb)`.
- **Baseline**: `Embedding → Bidirectional(LSTM(h)) → Dense(5)`. Output in logit, la sigmoide si applica in inferenza.
- **Stacked**: `Embedding → Bidirectional(LSTM(h, return_sequences=True)) → Bidirectional(LSTM(h)) → Dense(5)`.
- **Iperparametri** (liberi; i layer invece non si possono cambiare, FAQ):
  - `h=128`, input `dropout=0.2` sulle LSTM, `recurrent_dropout=0` per tenere cuDNN;
  - Adam con lr 1e-3, batch 64, fino a 20 epoche;
  - early stopping (`EarlyStopping` nativo con `restore_best_weights`) su `val_macro_f1` @0.5, che `MacroF1Callback` calcola a ogni epoca; patience 3;
  - embedding **congelato**: con 15k clausole, aggiornare 0,9M parametri porta overfitting. È un iperparametro (`LSTMHyperparams.trainable_embeddings`).
- **Loss**: `WeightedBCE(pos_weight)` implementata con `tf.nn.weighted_cross_entropy_with_logits`.

## Task 5 — Training e valutazione

- `run_lstm(exp, arch, seed, imbalance="pos_weight", emb="glove")`. Tutto è un iperparametro, così lo stesso codice serve anche ai bonus.
- 2 modelli × 3 seed. Per ogni run si calcolano:
  - probabilità su val e test;
  - metriche @0.5 e con soglie per categoria (griglia 0.05–0.95 ottimizzata **solo su validation**, poi applicata a test).
- Metriche (sklearn, `zero_division=0`):
  - macro precision, recall e F1 sulle 5 categorie;
  - F1 per categoria;
  - su validation e test;
  - **media ± std (ddof=1) sui seed**.
- L'accuracy non compare.
- Riferimento banale: un predittore che dice sempre 0 (e un `DummyClassifier` stratificato) mostra perché l'accuracy inganna e dà il pavimento della macro-F1.
- Tabella riassuntiva (pandas → anche LaTeX via `to_latex` per il report).
- Il modello migliore si sceglie con la **val macro-F1**.

## Task 6 — Transformers (HF Trainer, PyTorch)

- `nlpaueb/legal-bert-base-uncased`, input testo de-PTB-izzato (passi 1–3 del Task 2a), **non** lemmatizzato.
- `tokenizer(..., truncation=True, max_length=256)`, `DataCollatorWithPadding`, label float di dimensione 5.
- `problem_type="multi_label_classification"`, `id2label` e `label2id`.
- Loss pesata passata con `Trainer(compute_loss_func=weighted_bce_torch(POS_WEIGHT))`: è la stessa strategia del Task 2b e non serve una sottoclasse di `Trainer`. Serve transformers ≥ 5, che il notebook installa su Colab.
- `TrainingArguments`:
  - lr 2e-5, 4 epoche, batch 16/64, `weight_decay=0.01`, `warmup_steps=0.1` (in v5 un float è un rapporto; `warmup_ratio` non esiste più), `fp16` su GPU;
  - `eval_strategy="epoch"` / `save_strategy="epoch"`, `load_best_model_at_end`, `metric_for_best_model="macro_f1"`, `save_total_limit=1`;
  - `report_to="wandb"`, `seed=seed`.
- 3 seed. `trainer.predict` restituisce i logit di val e test, poi soglie e metriche si calcolano come nel Task 5 con le **stesse funzioni**.
- Tra un seed e l'altro: `del model, trainer; gc.collect(); torch.cuda.empty_cache()`, e si cancellano i checkpoint intermedi in `hf_runs/`.
- Pesi salvati in **fp16** con `save_pretrained`, ~220 MB. Le probabilità salvate vengono calcolate con i pesi già arrotondati a fp16, quindi si riproducono esattamente dal checkpoint condiviso.
- Stima dei tempi su T4: circa 6–10 minuti per seed.

## Bonus — Sezione 7 "Extensions" del notebook

Ogni estensione cambia un solo fattore e riusa `run_lstm` / `run_transformer`, con 3 seed e lo stesso protocollo del Task 5. I nomi degli esperimenti (cartelle `preds/<run>`, gruppi W&B) sono indicati tra parentesi.

1. **7.1 Strategie di imbalance**, sul miglior BiLSTM (`bilstm-stacked`):
   - `no-weighting`: BCE semplice. Con soglia 0.5 è il modello senza mitigazione, con le soglie tunate è il threshold tuning da solo;
   - `full-ratio`: `pos_weight = N⁻/N⁺` (30–210), per verificare che sia troppo aggressivo come sostiene il Task 2b;
   - `oversampling`: BCE semplice; ogni clausola con etichette ripetuta `round(max_c √(N⁻_c/N⁺_c))` volte, cioè lo stesso peso del Task 2b applicato duplicando invece che nella loss.
2. **7.2 Law2Vec vs GloVe** (`bilstm-stacked-law2vec`):
   - download di `Law2Vec.100d.txt` da archive.org in `data/` (non versionato), con controllo MD5, e caricamento con `KeyedVectors.load_word2vec_format`;
   - stesso vocabolario e stessi id del Task 3, cambia solo la matrice; lookup con le cifre normalizzate in `D`;
   - i token solo di val/test che Law2Vec non sa rappresentare ricevono il vettore `<UNK>`;
   - report: OOV dei due modelli (con e senza normalizzazione delle cifre), righe della matrice per origine, tasso di `<UNK>` su val/test.
3. **7.3 Schedule del learning rate** (`bilstm-stacked-<variante>`), sul miglior BiLSTM:
   - varianti: `constant-clip`, `plateau-loss`, `plateau-f1`, `cosine`, `plateau-loss-clip`, `cosine-clip` (ReduceLROnPlateau ×0.5 con pazienza 2 e minimo 1e-5, CosineDecay da 1e-3 a 1e-5 in 20 epoche, `clipnorm = 1.0`);
   - parametri `lr_schedule` e `clipnorm` di `LSTMHyperparams`, gestiti da `run_lstm`;
   - le varianti usano pazienza 5 invece di 3. La variante di controllo `constant-p5` (learning rate costante, pazienza 5) separa i due effetti: `constant-p5` contro il riferimento misura la pazienza, ogni schedule contro `constant-p5` misura lo schedule;
   - si tiene il learning rate costante se nessuna variante è significativamente migliore.
4. **7.4 bert-base-uncased e roberta-base** (`bert-base`, `roberta-base`): stesso `run_transformer`, stessi iperparametri. bert-base cambia solo i dati di pre-training; RoBERTa è un generalista più forte (più dati, niente next-sentence prediction, BPE case-sensitive). Delta per categoria rispetto a LEGAL-BERT e confronto dei tokenizer (subword per parola, split di termini legali). Copre i suggerimenti "transformer generalista" e "altri modelli HuggingFace".
5. **7.5 Contesto del documento** (`legal-bert-context`):
   - input `[CLS] clausola [SEP] fine della precedente [SEP] inizio della successiva [SEP]`, vicini solo dallo stesso `document_ID` (il notebook verifica che ogni documento sia un blocco contiguo di righe);
   - 48 parole per vicino, contesto tagliato a 128 token (`CFG.max_context_bert`);
   - la clausola è codificata esattamente come nella sezione 6: il contesto è tokenizzato a parte e aggiunto come secondo segmento. `truncation="only_second"` non si usa perché va in errore sulle clausole che da sole superano 256 token.
6. **7.6 Riepilogo** di tutti i modelli e scelta del migliore sulla val macro-F1.
7. **7.7 Paired bootstrap** sul test (10.000 ricampionamenti, macro-F1 mediata sui 3 seed, IC 95% e p-value a due code, correzione di Bonferroni) per 16 confronti: stacked vs baseline, le 3 strategie di imbalance, Law2Vec vs GloVe, `constant-p5` vs riferimento, le 6 varianti di schedule vs `constant-p5`, LEGAL-BERT vs miglior BiLSTM, LEGAL-BERT vs bert-base, LEGAL-BERT vs roberta-base, contesto vs senza contesto.

Budget stimato su Colab (T4) per i run nuovi:
- 33 run LSTM (imbalance, Law2Vec e schedule con il controllo): pochi minuti ciascuno, l'oversampling un po' di più;
- 6 run bert-base e roberta-base: come LEGAL-BERT;
- 3 run con contesto: circa 2–3 volte LEGAL-BERT, perché le sequenze sono più lunghe.

Se Colab si disconnette si riparte dai run che mancano.

## Task 7 e 8 — Error analysis e Report (**AI vietata: li fa lo studente**)

Claude **non** scrive codice, testo o analisi per questi task. Il passaggio di consegne allo studente comprende:
- `artifacts/preds/<run>/probs.npz` e `results.json` (soglie, metriche, history) per ogni run;
- le tabelle dei Task 5 e 6;
- le learning curve disponibili su W&B e in `results.json`.

In ordine di consegna, i compiti dello studente sono:
1. Error analysis sul test set: matrici di confusione per categoria, curve PR, clausole sbagliate, OOV, confusione `CR`/`TER`, multi-label.
2. Report di massimo 2 pagine con il template LaTeX del corso, che include il link alla cartella dei pesi (gdown).

## Ordine di implementazione

1. Setup della repo:
   - `.gitignore` con `data/`, `artifacts/weights/`, `artifacts-debug/`, `wandb/`, `*.h5`, `*.safetensors`, `.ipynb_checkpoints`;
   - `requirements.txt` e scheletro del README.
2. Notebook, sezione 0: config, `MODE`, gdown, W&B, seed, memoria GPU.
3. Task 1 e 2 (girano su CPU in locale).
4. Task 3: vocabolario, matrice degli embedding, report OOV.
5. Task 4 e 5: modelli Keras, `MacroF1Callback`, `run_lstm`, `get_or_train` e `save_run`, tabelle.
6. Task 6: `run_transformer` e `WeightedLossTrainer`.
7. Primo giro completo su Colab in `MODE="train"`. Poi si fa il sync locale delle predizioni e il commit in git.
8. Bonus 1→4.
9. Pulizia finale del notebook: niente celle di test, output rieseguiti in modalità download.

## Verifica

- **Smoke test locale su CPU**: flag `DEBUG_SUBSET=True` che usa 500 clausole del train, 1 epoca e 1 seed. Deve:
  - completare il notebook intero, BERT incluso su 64 esempi;
  - scrivere gli artifacts nel formato atteso;
  - ricaricare pesi e vocabolario e riprodurre le stesse probabilità (round-trip di `save_run` e `load_run`).
- **Controlli sui dati**: la tabella di statistiche del Task 1 coincide con quella della traccia; nessun token `-lrb-` resta dopo il cleaning; `assert` su shape (N,5) e dtype float32.
- **Su Colab**: run completo in `MODE="train"`. I run devono comparire su W&B raggruppati per esperimento, con learning curve e val macro-F1 per epoca.
  - Valori attesi: BiLSTM ~40–55, LEGAL-BERT ~60–75 di macro-F1.
- **Test gdown**: in un runtime Colab nuovo, `MODE="download"`. Il notebook deve girare fino in fondo **senza training** e riprodurre esattamente le tabelle. È il test di quello che vedranno i colleghi.
