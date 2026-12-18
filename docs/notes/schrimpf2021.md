# Schrimpf et al. 2021: notițe

**Schrimpf, Blank, Tuckute, Kauf, Hosseini, Kanwisher, Tenenbaum, Fedorenko (2021).** *The neural architecture of language: Integrative modeling converges on predictive processing.* PNAS 118(45), e2105646118. DOI: [10.1073/pnas.2105646118](https://doi.org/10.1073/pnas.2105646118) · BibTeX: `schrimpf2021neural`

## 1. Întrebarea articolului

**Ce întrebare pun autorii?**
Autorii vor să vadă cât de bine pot modelele de limbaj (ANN-uri din ML) să explice ce se întâmplă în creier (și inclusiv în comportament) când facem language processing. Pornesc de la ideea că încă nu avem o explicație „neural-mecanistică” a felului în care creierul extrage sensul din limbaj, iar studiul ăsta e un prim pas. 

Cele mai puternice modele prezic răspunsurile neuronale și comportamentale aproape cât de bine permite zgomotul din date. În plus, modelele care prezic mai bine cuvântul următor (next-word prediction) prezic și creierul mai bine. De aici trag concluzia că predictive processing modelează fundamental felul în care creierul înțelege limbajul.

**„Integrative modeling”** e o abordare luată din neuroștiința vederii. Nu se testează un singur model pe un singur set de date. Leagă activitatea computațională, activitatea creierului și comportamentul pe multe modele și multe seturi de date deodată. Fiecare model primește trei scoruri:
- brain score: cât de bine prezice fMRI/ECoG;
- behavioral score: cât de bine prezice timpii de citire;
- computational task score: cât de bine face o sarcină (de exemplu next-word prediction).

Contează mai puțin care model câștigă și mai mult ce tendințe apar între modele, adică ce proprietăți fac un model să semene cu creierul.

**Dincolo de „prezic bine”:** rețelele mari pot fi tratate ca ipoteze despre ce calculează creierul. Vor să afle ce sarcină de antrenare și ce arhitectură duc la reprezentări asemănătoare cu ale creierului. Două rezultate susțin ideea că sistemul de limbaj din creier e optimizat pentru predicție:
- performanța pe next-word prediction corelează cu brain score-ul, iar performanța pe alte sarcini de limbaj nu;
- modelele care se potrivesc cel mai bine cu creierul sunt exact cele antrenate să prezică cuvântul următor (transformerii unidirecționali, GPT-2).

Mai arată și că arhitectura contează singură: modelele neantrenate au deja scoruri peste nivelul întâmplării (punctul 3).

## 2. Datele și metoda

**Modele:** 43, din trei familii:
- embeddings (3): GloVe, ETM, word2vec;
- recurente (2): lm_1b și skip-thoughts;
- transformeri (38, din HuggingFace): BERT, RoBERTa, XLM, XLM-RoBERTa, Transformer-XL, XLNet, CTRL, T5, ALBERT, GPT etc.

Cel mai mare ca features e GPT2-xl (48 de straturi, 78.400 de features). Pentru noi contează GPT-2 de bază: 12 straturi, 9.984 de features, embedding de 768 (Tabelul S1).

**Seturi de date:**

| Set | Măsurătoare | Materiale | Prezentare | Unitatea comparată |
| --- | --- | --- | --- | --- |
| Pereira2018 | fMRI | pasaje scurte pe teme diverse | citite câte o propoziție | propoziția |
| Fedorenko2016 | ECoG | propoziții de 8 cuvinte | citite câte un cuvânt | cuvântul |
| Blank2014 | fMRI (serii de timp BOLD) | povești naturale de ~5 min | ascultate | fragment de 2 s (un TR) |

În toate, răspunsurile se iau doar din voxelii/electrozii selectivi pentru limbaj (localizer: propoziții > non-cuvinte). Setul comportamental e Futrell2018: timpi de citire self-paced pe Natural Stories Corpus.

**Pereira2018 în detaliu:**
- Exp. 2 (n = 9) și Exp. 3 (n = 6), deci 10 participanți unici; 5 au făcut ambele experimente.
- Exp. 2: 384 de propoziții (96 de pasaje × 4), de 7–18 cuvinte. Exp. 3: 243 de propoziții (72 de pasaje × 3 sau 4), de 5–20 de cuvinte.
- Fiecare propoziție stă pe ecran 4 s, urmată de 4 s de fixație. Fiecare participant a citit fiecare propoziție de 3 ori; se face media, deci rămâne un singur răspuns per propoziție per voxel. Din cauza repetițiilor, Pereira are cel mai mare plafon dintre seturi.
- Răspunsul estimat cu un GLM în SPM5. Voxeli de 2 mm, smoothing de 4 mm.
- Voxeli: rețeaua de limbaj fronto-temporală, ambele emisfere, 12 măști (câte 6 pe emisferă: IFGorb, IFG, MFG, AntTemp, PostTemp, AngG); în fiecare se păstrează cei mai responsivi 10%. Total 13.553 de voxeli, ~1.355 de om. Matrici: 384 × 12.195 (Exp. 2) și 243 × 8.121 (Exp. 3).
- Față de Pereira et al. 2018: au scos un participant scanat la Princeton și au inclus doi participanți excluși în studiul original.
- Scorurile modelelor pe cele două experimente corelează la r = 0,94. Între seturi: Pereira–Fedorenko r = 0,50, Pereira–Blank r = 0,63.

**Cum se calculează scorul** (Methods 5–7 și SI):
1. **Activările modelului.** Propozițiile intră cuvânt cu cuvânt, grupate pe temă / poveste („grouped by topic / story”), ca să aproximeze experimentul cu oamenii. Transformerii primesc și contextul de dinainte (maximum 512 tokeni), dar niciodată ce urmează. Pentru o propoziție se ia reprezentarea ultimului cuvânt; la embeddings, media cuvintelor.
2. **Regresie liniară**, separat pentru fiecare strat: fiecare voxel e o sumă ponderată de unități din model. În articol scrie doar „linear regression”, fără nimic despre regularizare.
3. **5 fold-uri:** antrenare pe 80% din stimuli, test pe 20%, de 5 ori. La Pereira, stimulul e propoziția. Cele două experimente sunt tratate separat, apoi se face media.
4. **Corelația:** Pearson r per voxel pe stimulii de test, mediat pe cele 5 fold-uri.
5. **Agregarea:** mediana pe voxelii fiecărui participant, apoi mediana pe participanți. Eroarea e m.a.d. între participanți.
6. **Normalizarea:** scorul se împarte la noise ceiling → brain score în [0, 1]. Se raportează cel mai bun strat; alegerea se generalizează între Exp. 2 și Exp. 3 (r = 0,95).

→ de comparat cu cei 6 pași din PLAN_ECHIPA.md §3

**Plafonul de zgomot:** cât de bine ar prezice „cel mai bun model posibil al unui om mediu”, ținând cont de zgomot.
- Se iau subeșantioane de s participanți (s de la 2 la n); un participant țintă e prezis din ceilalți s − 1, cu aceeași regresie + corelație.
- Se potrivește curba v = v₀ · (1 − e^(−x/τ₀)) **[de verificat: formula e imagine în articol]** și se extrapolează la infinit participanți, cu 100 de bootstrap-uri per voxel. Plafonul = mediana lui v₀ pe voxeli.
- La Pereira: doar cei 5 participanți care au făcut ambele experimente, cu 10 subeșantioane aleatoare.
- Valori: Pereira2018 = 0,32, Fedorenko2016 = 0,17, Blank2014 = 0,20, Futrell2018 = 0,76. În vedere (IT la maimuțe): 0,82.

**Sarcinile de limbaj:** next-word prediction pe WikiText-2, cu greutățile modelului înghețate și doar un decoder liniar antrenat (scor = perplexitate); GLUE (8 sarcini), tot cu readout liniar.

## 3. Rezultatul principal

**Cel mai bun model:** GPT2-xl ajunge la aproape 100% din plafon pe Pereira2018 (r brut ≈ 0,32) și pe Fedorenko2016, dar doar 32% pe Blank2014. Cele mai predictive sunt straturile de la mijloc spre final. Embedding-urile (GloVe) au scoruri mici pe toate seturile.

**Next-word prediction ↔ brain score:** r = 0,44, p < 0,01 (medie pe cele 3 seturi); semnificativ pentru Pereira2018 și Blank2014, pozitiv dar nesemnificativ pentru Fedorenko2016. Relația se păstrează și în interiorul fiecărei clase de modele.
**GLUE ↔ brain score:** nu corelează (r = 0,03 **[de verificat]**).
**Comportament:** next-word ↔ timpi de citire r = 0,67; brain score ↔ timpi de citire r = 0,65.

**Modelele neantrenate** (ponderi aleatoare de la inițializare, doar regresia antrenată; exact situația noastră cu GPT-2 neantrenat):
- multe au deja scoruri mult peste nivelul întâmplării;
- GPT2-xl neantrenat ajunge la ~51% în medie, doar ~20% sub varianta antrenată;
- antrenarea crește scorurile în medie cu 53%;
- scorul neantrenat prezice scorul antrenat (r = 0,74);
- pe Pereira2018 antrenarea ajută cel mai mult (+85% **[de verificat]**);
- controale: un embedding aleator de aceeași dimensiune ca GPT2-xl ajunge sub 15%; suprapunerea de n-grame între train și test e mică; scorurile se păstrează cu RDM (fără fitting).
- Interpretarea lor: arhitectura contribuie mult (analogie cu evoluția), antrenarea ar corespunde învățării.

**Limitări recunoscute de autori:**
- **Datele:** puține seturi cu raport semnal-zgomot mare; chiar și Pereira, cu 3 repetiții, are plafonul 0,32, față de 0,82 în vedere.
- **Maparea pe anatomie:** nu se știe ce părți din model corespund căror regiuni din rețeaua de limbaj.
- **Modele off-the-shelf:** ca să separe arhitectura, sarcina și datele, ar trebui reantrenate multe modele de la zero.
- **Lipsa sensului:** modelele n-au cunoștințe despre lume; asta ar putea explica scorul mic pe Blank2014.

## 4. Ce preluăm noi

PENDING (de completat după PLAN_ECHIPA.md și notițele Mariei la Kauf)

## Întrebări rămase

PENDING
