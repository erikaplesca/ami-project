# Antonello et al. 2023: notițe

**Antonello, Vaidya, Huth (2023).** *Scaling laws for language encoding models in fMRI.* NeurIPS 36. arXiv: [2305.11863](https://arxiv.org/abs/2305.11863) · Cod: [HuthLab/encoding-model-scaling-laws](https://github.com/HuthLab/encoding-model-scaling-laws) · BibTeX: `antonello2023scaling`

## 1. Întrebarea articolului

În AI, o „scaling law” spune că performanța unui model crește într-un mod previzibil când îl faci mai mare sau îl antrenezi pe mai multe date. Autorii verifică **dacă regula asta se aplică și când vrem să prezicem activitatea creierului**: un LLM mai mare prezice mai bine răspunsul fMRI?

Cresc două lucruri:
- **mărimea modelului**: de la 125M la 175B de parametri;
- **datele fMRI per om**: de la 1 la ~95 de povești ascultate.

**De ce contează:** până atunci aproape toată lumea folosea GPT-2. Dacă modelele mai mari prezic mai bine, înseamnă că studiile de până atunci ar fi putut obține rezultate mai bune doar schimbând modelul. Un encoding model mai bun e și mai util: îl poți interpreta, poți decoda limbaj din creier sau poți genera stimuli noi.

## 2. Datele și metoda

**Datele:** 3 participanți, dar **~20 de ore de fMRI fiecare** (~95 de povești din podcasturi, ascultate la căști). Testul se face pe 3 povești separate, ascultate de 5–10 ori fiecare. Analizează tot cortexul.

**Față de Pereira2018** (setul nostru):

| | Antonello | Pereira2018 |
| --- | --- | --- |
| Participanți | 3 | 10 |
| Date per om | ~20 h | 384 sau 243 de propoziții |
| Stimulii | ascultați | citiți |
| Voxeli | tot cortexul | doar rețeaua de limbaj (~1.355) |
| Test | povești noi, nevăzute | 5-fold CV pe aceleași propoziții |

Pe scurt, ei au **puțini participanți, dar foarte multe date de la fiecare** (un dataset „deep”). La noi, datele unui participant reprezinta cam 1–2 povești de-ale lor.

**Modelele:**
- limbaj: **OPT** (125M → 175B) și **LLaMA** (33B, 66B). Efectul mărimii îl măsoară doar pe OPT, ca să compare modele din aceeași familie;
- audio: **Whisper**, HuBERT, WavLM, care lucrează direct pe sunet.

**OPT-125M are exact dimensiunile lui GPT-2 mic** (12 straturi, 768), deci GPT-2-ul nostru corespunde primului punct de pe graficul lor.

**Trăsăturile:** dau modelului textul poveștii și iau activările fiecărui cuvânt, din fiecare strat, cu 256–512 tokeni de context. Pentru că semnalul fMRI apare cu câteva secunde întârziere, folosesc și trăsăturile cuvintelor auzite cu 2, 4, 6 și 8 s înainte.

**Regresia:** **ridge**, câte una pentru fiecare voxel și strat. Articolul nu spune cum aleg α (de căutat în cod).

**Împărțirea datelor:** antrenează pe ~95 de povești și testează pe **povești întregi pe care modelul nu le-a văzut deloc**. E echivalentul lui `--split passage` de la noi.

**Scorul:** corelația Pearson (r) pentru fiecare voxel pe poveștile de test, apoi media pe tot cortexul.

**Plafonul e diferit de cel al lui Schrimpf:**
- **Schrimpf:** cât de bine prezici un om din *alți oameni*. O singură valoare per dataset (0,32).
- **Antonello:** cât de asemănător răspunde *același voxel* când participantul aude aceeași poveste de mai multe ori. O valoare per voxel.

Deci scorurile normalizate din cele două articole (și 0,837 al nostru) **nu se pot compara direct**.

## 3. Rezultatul principal

**Un model mai mare ajută, dar doar până la un punct:**
- performanța crește cu ~4,4% de fiecare dată când numărul de parametri crește de 10 ori (creștere logaritmică); de la 125M la 30B câștigul e ~15%;
- **peste 30B nu mai crește.** Explicația lor: modelele mari au atât de multe trăsături (lățime × 4 întârzieri) încât depășesc numărul de exemple de antrenare (~33.000 de puncte de timp). Regresia nu mai are destule date ca să estimeze atâtea ponderi;
- LLaMA e cu ~5% mai bun decât OPT, probabil pentru că a fost antrenat pe mult mai mult text.

**Mai multe date ajută mult mai mult:** performanța crește cu 122% de fiecare dată când numărul de povești crește de 10 ori și nu se plafonează. **Datele contează mult mai mult decât mărimea modelului.**

**Stratul cel mai bun:** la OPT, pe la **3/4 din adâncime** (la OPT-125M, stratul 9 din 12). La LLaMA cel mai bun strat e mai aproape de început, iar autorii nu știu de ce.

**Unde prezic bine:** corelații de până la r = 0,82 în zonele de limbaj și în prefrontal. Zonele unde modelele sunt aproape de maximul posibil: precuneus și cortexul auditiv de nivel înalt. Zona unde mai e mult de câștigat: angular gyrus.

**O problemă pe care o descoperă:** cu context lung, modelul „știe” cât de departe e de începutul poveștii. Asta coincide cu o variație lentă a semnalului fMRI de la începutul scanării și poate crește artificial scorul cu până la 20%. Soluția lor: scot primele 100 s din test.

**Limitări:**
- doar 3 participanți;
- platoul de la 30B vine din lipsa datelor, nu neapărat din modele;
- problema cu contextul, dacă nu e corectată;
- nu știu de ce LLaMA se comportă altfel pe straturi;
- cost de calcul uriaș.

## 4. Ce preluăm noi

**Designul nostru 2×2 e exact la mijloc între Schrimpf și Antonello:**

| | propoziții amestecate | pasaje întregi ținute deoparte |
| --- | --- | --- |
| **OLS** | Schrimpf | combinație |
| **ridge** | combinație | Antonello / Huth |

Schimbăm câte un lucru odată, ca să vedem care contează:
- dacă scorul **scade la split pe pasaje**, o parte din scorul lui Schrimpf venea din faptul că propoziții din același pasaj erau și în train, și în test;
- dacă **ridge schimbă mult scorul**, regresia simplă era instabilă.

**Atenție:** când alegem α pentru ridge prin CV, și CV-ul intern trebuie făcut pe pasaje, altfel reintroducem exact scurgerea de informație (data leakage) pe care vrem s-o eliminăm.

**Ce ne spune articolul despre noi:**
- **GPT-2 mic nu e problema principală:** chiar și un model de ~240× mai mare (OPT-30B) aduce doar ~15% în plus;
- **stratul cel mai bun** ar trebui să fie pe la 8–9 din 12, ceea ce se potrivește și cu Schrimpf;
- **ridge ar trebui să ajute mult:** avem 768 de trăsături și doar ~200–300 de propoziții de antrenare per fold. Avem mai multe trăsături decât exemple, exact situația în care, după ei, regresia devine instabilă;
- **nu putem obține** scoruri absolute mari (avem puține date), o lege de scaling (un singur model) sau o comparație cu plafonul lor per voxel;
- **risc:** la noi, contextul din pasaj îi spune modelului a câta propoziție e. Asta ar putea crește artificial scorul, ca la ei (legătura cu Feghhi 2024).

**Legătura cu Huth 2016** (același laborator): povești ascultate, puțini oameni cu multe date, ridge per voxel cu întârzieri, test pe povești separate. Diferența: Huth 2016 se uita la *ce* reprezintă fiecare zonă, cu vectori de cuvinte fără context. Antonello se uită la *cât de bine* prezic LLM-urile, în funcție de mărime.

## Întrebări rămase

- [ ] Cum aleg α la ridge, și e unul per voxel sau comun? De căutat în codul lor.
- [ ] De ce LLaMA are vârful în straturi timpurii, iar OPT pe la 3/4?
- [ ] Platoul de la 30B dispare cu mai multe date?
- [ ] Cât de mare e la noi efectul „poziției în pasaj”?
