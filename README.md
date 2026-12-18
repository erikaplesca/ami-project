# Can language models predict brain activity?

Project for the course **Archaeology of Intelligent Machines** (FMI, University of Bucharest, 2026–2027), by Erika Plesca, Maria Dăianu and Roberta Virghileanu.

[Schrimpf et al. (2021)](https://www.pnas.org/doi/10.1073/pnas.2105646118) showed that GPT-2 predicts fMRI responses to sentences very well, close to the noise ceiling. We wanted to see how much of that holds up. We first reproduced their result on the Pereira2018 dataset, then changed two things in their method, one at a time:

- **the regression**: ordinary least squares (as in the paper) or ridge regression with a penalty chosen for every voxel;
- **the train/test split**: shuffled sentences (as in the paper) or whole passages kept together, so the model is never tested on a passage it has partly seen.

We compare five feature sets: a control made of sentence length and position in the passage, GloVe, BERT, GPT-2 and an untrained GPT-2.

## What we found

- Our reproduction gives the published scores: GPT-2 0.84 (0.83 in the paper), BERT 0.57, GloVe 0.13.
- When whole passages are held out, all scores drop by a factor of 2 to 9. GPT-2 goes from 0.84 to 0.37.
- With the original method GPT-2 beats every other feature set for all 10 participants. With held-out passages it is no longer better than the length + position control (higher for 4 of 10 participants, p = 0.63).
- GPT-2 still beats the untrained GPT-2 (9 of 10 participants), so training does matter.
- The best layer moves from the last block of GPT-2 to the middle of the network (block 5).

The full numbers, tables and figures are in `results/` and in the report.

## The code

The feature extraction and the reproduction follow the original code of Schrimpf et al., [neural-nlp](https://github.com/mschrimpf/neural-nlp) (commit `6e1a989`, MIT license). neural-nlp needs Python 3.6/3.7, TensorFlow and packages from GitHub that no longer install (we tried), so we rewrote the same steps with current versions of PyTorch, Transformers and scikit-learn and checked the result against the scores they publish.

| File | What it does |
| --- | --- |
| `src/features.py` | sentence features for every model and layer, as in neural-nlp |
| `src/reproduce.py` | the original method: OLS, 5 folds over shuffled sentences, brain score |
| `src/regression.py` | our changes: `--regressor ols/ridge` and `--split sentence/passage` |
| `src/evaluation.py` | permutation test with FDR, paired Wilcoxon tests, scores per region |
| `src/fast_ridge.py` | the same ridge regression, faster when it is refitted many times |
| `src/results.py` | collects everything in `results/scores.csv` and makes the tables and figures |
| `src/voxel_semantics.py` | data loading and the per-voxel analysis we will do next |
| `notebooks/01_eda.ipynb` | exploratory analysis of Pereira2018 |
| `report/` | the report (ACL template), one file per section |

## How to run it

You need **Python 3.11** (brainscore-language needs numpy 1.26). Everything runs on a laptop CPU.

```bash
python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

python src/voxel_semantics.py --data-summary      # downloads Pereira2018 (35.6 MB) into data/raw/
python src/features.py --model gpt2               # also: bert-base-uncased, gpt2-untrained, glove, control, sentence-length
python src/reproduce.py --features data/features/gpt2_topic.npz
python src/regression.py --features data/features/gpt2_topic.npz --all
python src/evaluation.py --wilcoxon --roi
python src/evaluation.py --perm --n-perm 1000     # slow: refits everything for every permutation
python src/results.py
```

GloVe needs the `glove.840B.300d.zip` archive (about 2 GB) in `data/raw/glove/`. Feature extraction takes 1–3 minutes per model, the 2 × 2 design about 8 minutes per model.

## Who did what

- **Erika**: read Schrimpf 2021 and Antonello 2023; our recipe (`regression.py`), the exploratory data analysis, the data and regression sections.
- **Maria**: read Huth 2016 and Kauf 2024; data loading, the reproduction, GloVe and the control features, the introduction and the models section.
- **Roberta**: read Feghhi 2024 and Tuckute 2024; the statistics, tables and figures, the evaluation, results and limitations sections.
