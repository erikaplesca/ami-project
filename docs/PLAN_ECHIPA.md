# Planul echipei: ce avem, cum lucrăm, cine ce face

**Proiect:** Can LLMs predict human neural activations? · **Echipa:** Erika, Maria, Roberta
**Actualizat:** 17 decembrie 2026 · **Branch:** `maria` (de adus în `main` printr-un pull request)

Acesta e documentul de referință pentru raportul preliminar: ce s-a implementat, cum îți faci mediul de lucru, ce are de făcut fiecare și ce se scrie în fiecare fișier LaTeX. `docs/PLAN.md` rămâne ca istoric al planului inițial.

---

## 1. Ideea, într-un paragraf

Reproducem experimentul lui **Schrimpf et al. (2021)** pe setul fMRI **Pereira2018**, **urmând codul lor original, [neural-nlp](https://github.com/mschrimpf/neural-nlp)** (commit `6e1a989`, licență MIT). Nu inventăm o metodă nouă de la zero. Am transpus rețeta lor (cum se extrag trăsăturile, ce regresie, ce validare încrucișată, cum se agregă scorul, ce plafon de zgomot) în cod care rulează pe pachete actuale, pentru că neural-nlp cere Python 3.6/3.7, TensorFlow, Theano și pachete instalate de pe GitHub care nu se mai instalează. Am verificat reproducerea față de scorurile publicate de ei (`precomputed-scores.csv` din repository-ul lor). Pe această bază schimbăm apoi un singur lucru pe rând (regresia, împărțirea datelor) și adăugăm statistica care lipsește din articol.

**Cum descriem asta în raport și la prezentare:** „we reproduce the Pereira2018 brain-score benchmark of Schrimpf et al. (2021) following their original code (neural-nlp), re-implemented with current package versions and checked against their published scores”. Nu scriem nicăieri că am conceput pipeline-ul de la zero.

---

## 2. Mediul de lucru (o singură dată)

Trebuie **Python 3.11**. Brain-Score Language cere numpy 1.26, care nu există pentru Python 3.13 sau 3.14.

**Windows (PowerShell), în folderul proiectului:**
```powershell
git fetch origin
git checkout maria                 # sau main, după ce e adus acolo
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1         # dacă dă eroare: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

În VS Code: `Ctrl+Shift+P` → „Python: Select Interpreter” → `.venv`.

**Verificarea mediului** (fiecare comandă trebuie să ruleze fără erori):
```bash
python src/voxel_semantics.py --data-summary     # descarcă Pereira2018 (35,6 MB) în data/raw/
python src/voxel_semantics.py --demo --perm 200  # pipeline-ul pe date simulate
python src/results.py --demo                     # tabele și figuri pe scoruri inventate
```
`--data-summary` trebuie să afișeze 10 participanți, între 1.316 și 1.358 de voxeli fiecare, 168 de pasaje și 12 zone.

**Ce nu intră în git:** `.venv/`, `data/raw/` (datele și plafonul, se descarcă automat), `data/features/` (trăsăturile, se regenerează în 1–3 minute per model), PDF-urile articolelor din `docs/notes/`.

---

## 3. Ce e implementat deja

| Fișier | Ce face | Sursa rețetei |
| --- | --- | --- |
| `src/voxel_semantics.py` → `load_pereira()`, `--data-summary` | Descarcă `Pereira2018.language` din Brain-Score Language direct prin HTTP (funcția lor `load_dataset` dă eroare S3 în versiunea 2.3.1) și verifică SHA1. Pasajele = experiment + `passage_index` (168). Elimină voxelii cu valori lipsă (0–42 per participant). | Fișierul de date al Brain-Score Language |
| `src/features.py` | Vectorii propozițiilor pentru `gpt2`, `gpt2-untrained`, `bert-base-uncased`, pe cele 13 straturi. | `neural_nlp/models/implementations.py` |
| `src/reproduce.py` | Brain score-ul cu rețeta `PereiraEncoding`. Scrie scorurile per participant în `results/reproduction/<model>_topic.csv`. | `neural_nlp/benchmarks/neural.py` |
| `src/voxel_semantics.py` (restul) | Ridge pe pasaje, permutare pe pasaje, FDR, profil pe teme, cuvinte de top, PCA. Testat doar pe date simulate. | Propunerea noastră (etapa următoare) |
| `src/results.py` | Tabele și figuri din `results/scores.csv`. Testat doar pe scoruri inventate. | Al nostru |

### Rețeta neural-nlp, așa cum am reprodus-o

**Trăsăturile** (`features.py`):
- Fiecare propoziție e dată modelului după propozițiile anterioare din aceeași **temă**: 48 de „povești” = experiment + temă, în ordinea `stimulus_num`. README-ul neural-nlp recunoaște că participanții au citit pasajele în altă ordine, dar arată că rezultatele nu se schimbă. Opțiuni: `--context passage | none`.
- Fiecare propoziție e tokenizată separat; tokenii se concatenează.
- Vectorul propoziției e starea **ultimului token**, cu tot contextul anterior (maximum 512 tokeni). neural-nlp face asta pentru toate transformerele, inclusiv BERT.
- **Straturi:** GPT-2 `drop` + `encoder.h.0–11`, luate înainte de normalizarea finală; BERT `embedding` + `encoder.layer.0–11.output`.
- **Modelele neantrenate** sunt inițializate ca în `transformers` 2.3.0, versiunea din neural-nlp: toate greutățile ~ N(0; 0,02). Versiunile noi micșorează în plus greutățile `c_proj` ale GPT-2 cu 1/√24, ceea ce coboară scorul de la ~0,51 la 0,31.

**Scorul** (`reproduce.py`):
1. Fiecare experiment (384, 243) se notează separat, fără voxelii cu valori lipsă.
2. Validare încrucișată `KFold(5, shuffle=True, random_state=1)` pe **propoziții amestecate**.
3. Regresie OLS (`LinearRegression`).
4. Pearson r per voxel; medie pe fold-uri, apoi pe experimente.
5. Mediană pe voxelii fiecărui participant, apoi mediană pe participanți.
6. Împărțire la plafonul de zgomot din neural-nlp (`Pereira2018-encoding-ceiling`): **0,3186**. Eroarea e MAD-ul pe participanți, împărțit la plafon.

### Rezultatele reproducerii (din `results/reproduction/`)

| Model | Noi: cel mai bun strat | neural-nlp: cel mai bun strat | Strat cu strat |
| --- | --- | --- | --- |
| GPT-2 | `encoder.h.11`: **0,837 ± 0,141** | `encoder.h.11`: 0,826 ± 0,168 | r = 1,00; dif. max. 0,020 |
| BERT-base | `encoder.layer.11.output`: **0,571 ± 0,075** | același: 0,571 ± 0,072 | r = 1,00; dif. max. 0,024 |
| GPT-2 neantrenat | 0,496 / 0,525 / 0,516 (seed 0 / 1 / 2) | `encoder.h.5`: 0,535 ± 0,047 | r = 0,99; dif. max. 0,066 |
| GloVe (840B) | `projection`: **0,129 ± 0,057** | `projection`: 0,129 ± 0,054 | un singur „strat” |
| sentence-length | **0,177 ± 0,111** | – (nu e precalculat pe Pereira2018) | – |
| Control: lungime + poziție în pasaj | **0,296 ± 0,206** | – (variantă a noastră) | – |

La GloVe, 555 din 7.730 de cuvinte (7,2%) lipsesc din vocabular și primesc vectorul zero, ca în neural-nlp. Cele mai multe sunt cuvinte lipite de punctuație („keyboards.”), pentru că neural-nlp împarte propoziția doar după spații.

**De reținut pentru raport:** cu rețeta originală (propoziții amestecate), controlul banal lungime + poziție (0,296) obține un scor mai mare decât GloVe (0,129). E exact problema descrisă de Feghhi et al. (2024) și motivul pentru care rețeta noastră împarte datele pe pasaje.

Seed-urile 1 și 2 sunt în `gpt2-untrained-seed1_topic.csv` și `gpt2-untrained-seed2_topic.csv`.

**Comenzile care refac aceste rezultate:**
```bash
python src/features.py --model gpt2                     # ~1,5 min, descarcă modelul o dată
python src/features.py --model bert-base-uncased        # ~3 min
python src/features.py --model gpt2-untrained --seed 0
python src/features.py --model gpt2-untrained --seed 1 --tag=-seed1   # cu "=", altfel argparse
python src/features.py --model sentence-length
python src/features.py --model control
python src/features.py --model glove   # cere data/raw/glove/glove.840B.300d.zip (2,18 GB), vezi mai jos
python src/reproduce.py --features data/features/gpt2_topic.npz       # ~1,5 min per model
```

**GloVe:** arhiva oficială e și pe oglinda Hugging Face a grupului Stanford NLP (serverul nlp.stanford.edu poate să nu răspundă). Scriptul citește vectorii direct din arhivă, deci nu trebuie dezarhivată (5,6 GB):
```bash
mkdir -p data/raw/glove
curl -L -o data/raw/glove/glove.840B.300d.zip https://huggingface.co/stanfordnlp/glove/resolve/main/glove.840B.300d.zip
```

---

## 4. Cine ce face

Ordinea de lucru: Maria și Erika pot începe imediat, în paralel. Roberta începe statistica imediat pe modelele existente și o extinde când apar GloVe, controlul și condiția „a noastră”.

**Regula pentru `results/`:** fiecare scrie doar în folderul ei. Roberta le adună pe toate în `results/scores.csv`.

### Maria: GloVe, controlul, introducerea, asamblarea

**Cod**, în `src/features.py` (același format `.npz`, ca `reproduce.py` să le noteze fără modificări):
- [x] **GloVe**, ca `Glove` / `KeyedVectorModel` din neural-nlp:
  - vectori `glove.840B.300d` (cu majuscule; ~2 GB arhivă, de pus în `data/raw/glove/`);
  - cuvintele se obțin cu `sentence.split()`, fără lowercase;
  - un cuvânt absent din vocabular primește vectorul zero (și intră în medie);
  - propoziția = media vectorilor cuvintelor; un singur „strat”, numit `projection`;
  - ieșire: `data/features/glove_topic.npz`. Contextul nu contează, dar păstrăm sufixul ca toate fișierele să arate la fel.
  - Dacă 840B e prea mare, `glove.6B.300d` (822 MB), dar atunci în raport scriem că diferă de articol.
- [x] **Controlul**:
  - `sentence-length` ca în neural-nlp: `len(sentence.split(' '))`, un singur număr;
  - plus varianta noastră `length + position`: lungimea și poziția propoziției în pasaj (`control_features()` din `voxel_semantics.py`), inspirată de Feghhi et al. (2024).
  - Ieșire: `data/features/sentence-length_topic.npz` și `data/features/control_topic.npz`.
  - `word-position` din neural-nlp lucrează doar la nivel de cuvânt, deci nu se aplică pe Pereira2018.
- [x] Rulezi `reproduce.py` pe ele. Pentru GloVe, ținta e ~0,129 (am obținut 0,129).
- [ ] Rulezi și condiția Erikăi pe GloVe și control, după ce o termină.

**Raport:** `intro.tex`, `approach-models.tex`, abstractul și autorii din `report.tex`, `conclusions.tex` (coordonare), asamblarea și trimiterea formularului. Detalii în secțiunea 5.

**Prezentare:** Huth 2016 și Kauf 2024, problema și motivația, GloVe și controlul.

### Erika: punctul 2, „rețeta noastră”, și datele

**Cod:** un fișier nou, `src/regression.py`, care refolosește funcțiile din `reproduce.py` (`load_brain`, `load_ceiling`, `aggregate`) și schimbă doar două lucruri:
- [ ] `--regressor {ols, ridge}`. Ridge = `RidgeCV(alphas=np.logspace(-1, 5, 13), alpha_per_target=True)` după `StandardScaler`, ca în `fit_voxelwise()` din `voxel_semantics.py`.
- [ ] `--split {sentence, passage}`:
  - `sentence` = `KFold` ca în neural-nlp;
  - `passage` = `GroupKFold(5)` pe pasaje (experiment + `passage_index`), ca toate propozițiile unui pasaj să fie în același fold.
- [ ] Rulezi designul 2 × 2 (OLS/Ridge × propoziții/pasaje) pentru GPT-2, BERT și GPT-2 neantrenat. Combinația OLS + propoziții trebuie să dea exact rezultatul din `reproduce.py`; e testul că n-ai stricat nimic.
- [ ] Ieșire: `results/ours/<model>_<regressor>_<split>.csv`, cu aceleași coloane ca `results/reproduction/`, plus `r` per voxel salvat în `results/ours/voxels/` (`.npz`). Roberta are nevoie de el pentru FDR și pentru graficul pe zone.
- [ ] Notezi timpul de rulare pe laptopul tău (se cere în raport).

**Date:** notebook-ul `notebooks/01_eda.ipynb`, cu cifrele pentru secțiunea Data:
- participanți pe experiment, propoziții și voxeli per participant și per zonă;
- pasaje și teme, distribuția lungimii propozițiilor;
- distribuția răspunsurilor și cât de asemănători sunt participanții între ei;
- corelația răspunsului cu lungimea și poziția propoziției (justifică controlul).

**Raport:** `approach-data.tex` și `approach-regression.tex`. Detalii în secțiunea 5.

**Prezentare:** Schrimpf 2021 și Antonello 2023, datele, încercarea de a rula neural-nlp, cele două rețete.

### Roberta: punctele 3 și 4, statistica, tabelele și figurile

**Cod**, punctul 3, într-un fișier nou `src/evaluation.py`, care refolosește `permutation_test()` și `fdr_bh()` din `voxel_semantics.py`:
- [ ] **Voxeli semnificativi:**
  - permutare pe pasaje + FDR Benjamini–Hochberg, pentru cel mai bun strat al fiecărui model, cu Ridge și împărțire pe pasaje;
  - minimum 200 de permutări (cu n permutări, cel mai mic p posibil e 1/(n+1));
  - metrica `n_sig_voxels`, per participant.
- [ ] **Wilcoxon pereche** pe participanți: fiecare model vs. control, GPT-2 vs. GloVe, GPT-2 vs. GPT-2 neantrenat. Cu 10 participanți, cel mai mic p posibil e ~0,002; se menționează în raport.
- [ ] **Scorul pe zone:** mediana lui r pe fiecare dintre cele 12 zone (`roi`), cel mai bun strat, pentru GloVe și GPT-2.

**Cod**, punctul 4:
- [ ] Un script (sau o funcție în `results.py`) care adună `results/reproduction/*.csv`, `results/ours/*.csv` și rezultatele din `evaluation.py` în `results/scores.csv`. Formatul e cel din contract (secțiunea 6), cu coloana nouă `recipe`.
- [ ] `src/results.py` adaptat la `recipe`, care generează:
  - `reproduction_table.tex`: noi vs. neural-nlp, pentru toate cele 5 modele;
  - `main_table.tex`: modele × metode (brain score, `n_sig_voxels`), pentru fiecare rețetă;
  - `wilcoxon.tex`;
  - `layers.pdf`: scorul pe straturi pentru GPT-2, BERT și GPT-2 neantrenat, ambele rețete;
  - `roi.pdf`: scorul pe zone.

**Raport:** `approach-evaluation.tex`, `results.tex`, `limitations.tex`. Detalii în secțiunea 5.

**Prezentare:** Feghhi 2024 și Tuckute 2024, evaluarea, statistica, rezultatele.

---

## 5. Ce scriem în raport: fișier cu fișier

Raportul e în engleză, cu propoziții simple, explicat „pentru cineva care nu știe nimic despre subiect”. **Nicio cifră fără sursă:** fiecare număr vine din `results/`, din notebook-ul EDA sau dintr-un articol citat. Unde lipsește, rămâne `\todo{}`. Se citează doar din `report/custom.bib`. Fiecare editează doar fișierele ei (prima linie: `% OWNER:`).

| Fișier | Cine | Ce conține |
| --- | --- | --- |
| `report.tex` | Maria | Titlu, autori cu nume și email, abstract (ultima frază cu rezultatele principale), ordinea secțiunilor. La final: `\usepackage[review]{acl}` → `\usepackage{acl}`, se șterg toate `\todo` și `\owner`. |
| `sections/intro.tex` | Maria (+ fiecare bulletul ei) | **The problem**, **Our approach in short** (reproducem după neural-nlp, apoi schimbăm câte un lucru), **Why this project**, **Previous work** (cele 6 articole + Pereira; vezi `docs/notes/`), **Contributions per member**, **What we did not understand**, **What we learned**. |
| `sections/approach-data.tex` | Erika | **Code and data**: link spre repository și proveniența codului (paragraful de mai jos). **Software**: pachete și versiuni; încercarea de a rula neural-nlp (ce a cerut, ce n-a mers) și eroarea S3 din Brain-Score Language. **Data**: cine a colectat Pereira2018, cum, cu ce scaner, de ce îl folosim. **Exploratory data analysis**: doar cifre din notebook. |
| `sections/approach-models.tex` | Maria | Cele 5 seturi de trăsături (tabel) și cum se extrage vectorul unei propoziții după neural-nlp: contextul pe temă, ultimul token, cele 13 straturi, inițializarea modelelor neantrenate și cele 3 seed-uri, GloVe 840B cu vectorul zero pentru cuvinte lipsă, controlul. |
| `sections/approach-regression.tex` | Erika | Cele două rețete. **Reproducere**: OLS, KFold pe propoziții amestecate, experimente separate. **A noastră**: Ridge (grila de alpha), GroupKFold pe pasaje și de ce (scurgerea de informație dintre propozițiile aceluiași pasaj; Feghhi 2024; Kauf 2024 raportează ~0,35 → ~0,10 în r brut). Designul 2 × 2. Timpul de rulare. |
| `sections/approach-evaluation.tex` | Roberta | **Brain score**: pașii 4–6 ai rețetei și plafonul 0,3186, explicat simplu. **Voxeli semnificativi**: permutare pe pasaje, numărul de permutări, FDR. **Comparația modelelor**: Wilcoxon pereche, aceleași fold-uri pentru toate modelele. |
| `sections/results.tex` | Roberta | Tabelul reproducerii (noi vs. neural-nlp), tabelul principal, Wilcoxon, figura pe straturi, figura pe zone. Sub fiecare: 2–3 fraze despre **ce se vede**, doar din cifrele din tabel. |
| `sections/limitations.tex` | Roberta + toți | Puține date per participant; doar voxelii rețelei de limbaj; plafonul e luat din neural-nlp, nu recalculat; contextul pe temă nu e ordinea reală de citire; scorul modelului neantrenat depinde de versiunea bibliotecii (inițializarea) și de seed; dependențele vechi ale codului original. |
| `sections/conclusions.tex` | toți | Ce a ieșit, pe scurt; pașii următori (analiza per voxel, Huth 2016); reflecții sincere, cum cere șablonul. |

**Paragraful despre proveniența codului** (pentru `approach-data.tex`; Erika îl poate reformula):
> We follow the original code of \citet{schrimpf2021neural} (neural-nlp, commit 6e1a989): sentence features, regression, cross-validation, aggregation and noise ceiling follow their \texttt{PereiraEncoding} benchmark. Because neural-nlp depends on 2019--2020 packages that no longer install, we re-implemented this recipe with current versions of PyTorch, Transformers and scikit-learn, and checked it against the scores they publish in the same repository. The data file comes from Brain-Score Language and the noise ceiling from neural-nlp.

---

## 6. Contractul de date (`results/scores.csv`)

Coloane: `recipe, participant, model, regressor, split, layer, roi, metric, value`

| Coloană | Valori |
| --- | --- |
| `recipe` | `schrimpf` (din `results/reproduction/`), `ours` (din `results/ours/`) |
| `model` | `control`, `sentence-length`, `glove`, `bert-base-uncased`, `gpt2`, `gpt2-untrained` (seed-urile 1 și 2: `gpt2-untrained-seed1/2`) |
| `regressor` | `ols`, `ridge` |
| `split` | `sentence`, `passage` |
| `layer` | numele stratului ca în neural-nlp (`encoder.h.11`, `projection` etc.) |
| `roi` | `all` sau una dintre cele 12 zone (`LH_IFG`, `RH_PostTemp` etc.) |
| `metric` | `median_r` (r brut), `brain_score` (`median_r` / 0,3186), `n_sig_voxels` |

Fișierele din `results/reproduction/` nu au încă `recipe` și `split` (sunt `schrimpf` și `sentence`). Roberta le adaugă când adună totul.

---

## 7. Cum lucrăm în git

1. `maria` se aduce în `main` printr-un pull request.
2. Fiecare lucrează pe branch-ul ei, pornit din `main` (`git checkout -b erika`), cu commituri mici și mesaje în engleză.
3. Fiecare editează doar fișierele ei din `report/sections/` și din `results/` (vezi secțiunea 4), ca să nu apară conflicte.
4. Când o parte e gată: pull request către `main`, iar o colegă se uită peste el.

## 8. Lista de verificare înainte de trimitere

- [ ] Cel puțin 5 articole citate (avem 6 + Pereira 2018)
- [ ] Secțiunea de date: sursă, colectare, metodologie, validitate, utilizări anterioare
- [ ] EDA cu cifre din notebook
- [ ] 5 modele: control, GloVe, BERT, GPT-2, GPT-2 neantrenat
- [ ] 2 metode de evaluare (brain score, voxeli semnificativi) + Wilcoxon
- [ ] Reproducerea comparată cu scorurile neural-nlp
- [ ] Tabele și figuri în `results/`
- [ ] Codul rulează de la zero după secțiunea 2
- [ ] Contribuțiile fiecăreia în introducere
- [ ] Termenul confirmat cu profesorii (mid-term era 12 decembrie); formular: https://forms.gle/RDScb7Ja9EBKvMW98
