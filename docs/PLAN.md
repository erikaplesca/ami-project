# Raport preliminar: ce construim concret

> **Actualizare 17.12.2026:** reproducerea urmează acum codul original neural-nlp, iar sarcinile au fost reîmpărțite. Planul curent, mediul de lucru și ce scrie fiecare în raport sunt în `docs/PLAN_ECHIPA.md`. Acest fișier rămâne ca istoric al planului inițial; tabelul „Cine ce face” de mai jos e înlocuit de `PLAN_ECHIPA.md`.

**Proiect:** Can LLMs predict human neural activations?
**Echipa:** Erika, Maria, Roberta
**Formular de trimitere:** https://forms.gle/RDScb7Ja9EBKvMW98

Pentru primul raport **nu implementăm încă toată ideea cu semantica per voxel.** Construim fundația ei: datele, modelele, regresia și evaluarea, adică exact ce cere formularul. Analiza semantică apare în raport ca plan, eventual cu un prim rezultat mic.

## Cerințele formularului și cum le acoperim

| Cerința | Cum o acoperim |
| --- | --- |
| Minim 5 articole + ce s-a făcut până acum | Cele 6 articole împărțite pe echipă, plus Pereira 2018 (setul de date) |
| Prezentarea datelor + EDA | Pereira2018: sursă, cine l-a colectat, metodologie, validitate, la ce a fost folosit; notebook EDA |
| Minim 4 modele pentru comparație | Control, GloVe, BERT-base, GPT-2 small, GPT-2 neantrenat |
| Minim 2 metode de evaluare | Brain score; voxeli semnificativi (permutare + FDR); comparație Wilcoxon între modele |
| Raport, cod care rulează, date, rezultate | Structura repository-ului de mai jos |

## 1. Încărcarea datelor și EDA

- Un script care descarcă Pereira2018. Recomandat: **Brain-Score Language** (merge cu Python modern). Încercarea cu `neural-nlp` o descriem separat, ca răspuns la punctul 3 din laborator.
- Un notebook EDA care scoate:
  - câți participanți sunt, câte propoziții, câți voxeli are fiecare;
  - câte pasaje și teme, lungimea propozițiilor;
  - distribuția activității și cât de asemănători sunt participanții între ei;
  - cât de mult corelează activitatea cu lungimea și poziția propoziției (justifică controalele).
- Toate cifrele din secțiunea „Date” a raportului ies din acest notebook, nu din articole.

## 2. Cinci seturi de trăsături („modelele”)

| Model | Ce reprezintă |
| --- | --- |
| Control | Lungimea propoziției și poziția ei în pasaj |
| GloVe | Media vectorilor de cuvinte: semantică fără context |
| BERT-base | Context în ambele direcții |
| GPT-2 small | Context de la stânga la dreapta, pe toate cele 12 straturi |
| GPT-2 neantrenat | Aceeași arhitectură, cu greutăți aleatoare |

Toate rulează pe CPU în câteva minute (627 de propoziții). GPT-2 XL e opțional.

## 3. Regresia

- **OLS**, ca în articol (reproducerea).
- **Ridge**, ca alt model de regresie (punctul 5 din laborator).
- Ambele cu validare încrucișată în 5 părți, pe **pasaje întregi** (`GroupKFold`), separat pentru fiecare participant.

## 4. Evaluarea

- **Metoda 1, brain score:** corelația Pearson pe datele de test, mediana pe voxeli și participanți, normalizată la plafonul de zgomot (precalculat din benchmark). Comparabil direct cu articolul.
- **Metoda 2, voxeli semnificativi:** test de permutare pe pasaje + corecție FDR → câți voxeli prezice semnificativ fiecare model.
- **Comparația dintre modele:** test Wilcoxon pereche pe valorile celor 10 participanți („e GPT-2 semnificativ mai bun decât GloVe?”).

## 5. Rezultatele din raport

- Tabel: modele × metode de evaluare, separat pentru OLS și Ridge.
- Grafic: scorul pe straturi pentru GPT-2 și BERT.
- Grafic: scorul pe zonele rețelei de limbaj (prima bucată din „harta predictibilității”).

## Ce rămâne pentru etapa următoare

- Cuvintele de top per voxel și axele PCA (miezul ideii noastre).
- Partiționarea varianței: cât explică GPT-2 în plus față de GloVe și control.
- GPT-2 XL și modele mai mari.

Toate apar în raport la „Pași următori”, legate de problema identificată. Dacă rămâne timp: profilul pe teme (pasul 4a), un prim rezultat semantic simplu.

## Ce predăm

```
proiect/
  data/        scriptul care descarcă Pereira2018 (nu datele brute)
  src/         features.py, regression.py, evaluation.py
  notebooks/   01_eda.ipynb, 02_rezultate.ipynb
  results/     tabele .csv și figuri .png
  README.md    cum se rulează, de la zero, cu versiunile pachetelor
  raport.pdf
```

`voxel_semantics.py` are deja regresia, permutarea, FDR-ul și comparația dintre modele. Lipsesc încărcarea datelor reale, extragerea trăsăturilor și generarea tabelelor și figurilor.

## Cine ce face

| Persoana | Lectură | Cod | Raport |
| --- | --- | --- | --- |
| **Erika** | Schrimpf et al. 2021; Antonello et al. 2023 | Datele, EDA, trăsăturile (pașii 1–2) | „Date + EDA”, „Modele” |
| **Roberta** | Feghhi et al. 2024; Tuckute et al. 2024 | Regresia, evaluarea, statistica (pașii 3–4) | „Evaluare” |
| **Maria** | Huth et al. 2016; Kauf et al. 2024 | Rezultatele: tabele și figuri (pasul 5) | „Articole + ce s-a făcut”, „Problemă”, „Rezultate”, asamblarea și trimiterea |

## Lista de verificare înainte de trimitere

- [ ] Cel puțin 5 articole citate, cu ce s-a făcut până acum
- [ ] Secțiunea de date: sursă, colectare, metodologie, validitate, utilizări anterioare
- [ ] EDA cu cifrele scoase din date
- [ ] 5 modele rulate, cu OLS și Ridge
- [ ] Brain score + voxeli semnificativi + test Wilcoxon
- [ ] Tabele și figuri în `results/`
- [ ] Codul rulează de la zero după README
- [ ] Raportul trimis prin formular
