"""
Trăsăturile modelelor pentru cele 627 de propoziții din Pereira2018, după rețeta din neural-nlp
(Schrimpf et al. 2021, https://github.com/mschrimpf/neural-nlp, commit 6e1a989).

Ce preluăm din neural-nlp (neural_nlp/models/implementations.py și benchmarks/neural.py):
  - Contextul: propozițiile sunt date modelului una după alta, în cadrul unei „povești”
    (`listen_to(..., reset_column='story')`). În Pereira2018, o poveste = experiment + temă
    (48 de povești), în ordinea dată de stimulus_num. README-ul din neural-nlp spune că nu e
    ordinea în care au citit participanții (pasajele le-au fost arătate în ordine aleatoare),
    dar că rezultatele rămân practic aceleași. Alte variante: --context passage | none.
  - Fiecare propoziție e tokenizată separat, apoi tokenii se pun cap la cap (fără spațiu între
    propoziții), exact ca în `_PytorchTransformerWrapper.ModelContainer.__call__`.
  - Vectorul unei propoziții = starea ULTIMULUI token al ultimului cuvânt (`word_last`),
    calculată cu tot contextul de dinainte, cel mult 512 tokeni (511 + [CLS] la BERT).
    neural-nlp folosește word_last pentru TOATE transformerele, inclusiv pentru BERT.
  - BERT primește [CLS] la începutul poveștii; [SEP]-ul de la final nu contează la aliniere.
  - Straturile: la GPT-2, 'drop' (embedding-urile) + ieșirile blocurilor encoder.h.0..11
    (înainte de ln_f); la BERT, 'embedding' + encoder.layer.0..11.output. 13 straturi la fiecare.
  - Modelul neantrenat: aceeași arhitectură, cu greutăți inițializate aleator (seed fix).

Modelele fără context (tot după neural-nlp):
  - glove: glove.840B.300d (data/raw/glove/glove.840B.300d.zip), cuvintele = sentence.split()
    fără lowercase, vectorul zero pentru cuvintele care lipsesc, media pe cuvinte; stratul 'projection'.
  - sentence-length: numărul de cuvinte, len(sentence.split(' ')).
  - control (al nostru): lungimea propoziției și poziția ei în pasaj (Feghhi et al. 2024).
  'word-position' din neural-nlp lucrează doar la nivel de cuvânt, deci nu se aplică pe Pereira2018.

Rulare:
  python src/features.py --model gpt2
  python src/features.py --model gpt2-untrained
  python src/features.py --model bert-base-uncased
  python src/features.py --model glove            # după ce descarci arhiva GloVe
  python src/features.py --model sentence-length
  python src/features.py --model control
Ieșire: data/features/<model>_<context>.npz, cu stimulus_id, layers și X_<i> (627 x d).
"""
import argparse
from pathlib import Path

import numpy as np

from voxel_semantics import download_pereira

ROOT = Path(__file__).resolve().parent.parent
FEATURES_DIR = ROOT / "data" / "features"
MAX_TOKENS = 512


def load_stimuli():
    """Tabelul celor 627 de propoziții, în ordinea de citire (experiment, stimulus_num)."""
    from brainscore_core.supported_data_standards.brainio.assemblies import (
        AssemblyLoader, NeuroidAssembly)
    a = AssemblyLoader(cls=NeuroidAssembly, file_path=str(download_pereira())).load()
    stim = a.indexes["presentation"].to_frame(index=False)
    stim = stim.sort_values(["experiment", "stimulus_num"]).reset_index(drop=True)
    stim["passage"] = stim["experiment"].astype(str) + "." + stim["passage_index"].astype(str)
    return stim[["stimulus_id", "experiment", "stimulus_num", "story", "passage",
                 "passage_category", "sentence"]]


def context_groups(stim, context):
    if context == "topic":      # ca în Schrimpf et al. 2021
        return stim["story"].astype(str).to_numpy()
    if context == "passage":    # ca în Brain-Score Language / ordinea reală de prezentare
        return stim["passage"].to_numpy()
    if context == "none":
        return stim["stimulus_id"].astype(str).to_numpy()
    raise ValueError(context)


def load_model(name, seed=0, init="legacy"):
    """Modelul antrenat sau, pentru '<nume>-untrained', aceeași arhitectură cu greutăți aleatoare.

    init='legacy' reproduce inițializarea din transformers 2.3.0 (versiunea folosită de neural-nlp):
    toate greutățile ~ N(0, 0.02). Versiunile noi (>= 4.x) micșorează în plus greutățile c_proj
    ale lui GPT-2 cu 1/sqrt(2 * n_layer), iar asta schimbă mult scorul modelului neantrenat.
    """
    import torch
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    base = name.replace("-untrained", "")
    tok = AutoTokenizer.from_pretrained(base)
    if name.endswith("-untrained"):
        torch.manual_seed(seed)
        config = AutoConfig.from_pretrained(base)
        model = AutoModel.from_config(config)
        if init == "legacy":
            with torch.no_grad():
                for n, p in model.named_parameters():
                    if n.endswith("c_proj.weight"):
                        p.normal_(mean=0.0, std=config.initializer_range)
    else:
        model = AutoModel.from_pretrained(base)
    return tok, model.eval()


def layer_recorder(model):
    """Salvează ieșirile straturilor, cu numele lor din neural-nlp."""
    store, hooks = {}, []

    def keep(name):
        def hook(_module, _inp, out):
            store[name] = (out[0] if isinstance(out, tuple) else out).detach()
        return hook

    if hasattr(model, "h"):                       # GPT-2
        named = [("drop", model.drop)] + [(f"encoder.h.{i}", b) for i, b in enumerate(model.h)]
    else:                                          # BERT
        named = [("embedding", model.embeddings)] + [
            (f"encoder.layer.{i}.output", l.output) for i, l in enumerate(model.encoder.layer)]
    for n, m in named:
        hooks.append(m.register_forward_hook(keep(n)))
    return [n for n, _ in named], store, hooks


def extract(name, context="topic", seed=0, init="legacy", tag=""):
    import torch
    stim = load_stimuli()
    tok, model = load_model(name, seed=seed, init=init)
    layers, store, hooks = layer_recorder(model)
    is_bert = tok.cls_token is not None
    feats = {l: np.zeros((len(stim), model.config.hidden_size), np.float32) for l in layers}

    groups = context_groups(stim, context)
    for g in dict.fromkeys(groups):                # în ordinea în care apar prima dată
        rows = np.where(groups == g)[0]
        ids, ends = [], []
        for r in rows:                             # fiecare propoziție, tokenizată separat
            ids += tok.convert_tokens_to_ids(tok.tokenize(stim.at[r, "sentence"]))
            ends.append(len(ids) - 1)              # ultimul token al propoziției
        prefix = [tok.cls_token_id] if is_bert else []
        limit = MAX_TOKENS - len(prefix)
        # GPT-2 e cauzal: o singură trecere prin model dă aceleași stări ca trecerile cuvânt cu
        # cuvânt, cât timp povestea încape în fereastră. BERT vede în ambele direcții, așa că
        # fiecare propoziție are trecerea ei, doar cu contextul de dinainte (ca în neural-nlp).
        if not is_bert and len(ids) <= limit:
            with torch.no_grad():
                model(torch.tensor([ids]))
            for r, e in zip(rows, ends):
                for l in layers:
                    feats[l][r] = store[l][0, e].numpy()
        else:
            for r, e in zip(rows, ends):
                ctx = prefix + ids[max(0, e - limit + 1):e + 1]
                with torch.no_grad():
                    model(torch.tensor([ctx]))
                for l in layers:
                    feats[l][r] = store[l][0, -1].numpy()
    for h in hooks:
        h.remove()
    return save_features(f"{name}{tag}", context, stim, feats)


def save_features(name, context, stim, feats):
    """feats = dicționar strat -> matrice (627 x d), în ordinea din load_stimuli()."""
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    out = FEATURES_DIR / f"{name}_{context}.npz"
    layers = list(feats)
    np.savez_compressed(out, stimulus_id=stim["stimulus_id"].to_numpy().astype("U"),
                        layers=np.array(layers, dtype="U"),
                        **{f"X_{i}": np.asarray(feats[l], np.float32) for i, l in enumerate(layers)})
    d = feats[layers[0]].shape[1]
    print(f"Scris {out}: {len(stim)} propozitii x {len(layers)} straturi x {d}")
    return out


# ---------------------------------------------------------------- GloVe și controalele
GLOVE_ZIP = ROOT / "data" / "raw" / "glove" / "glove.840B.300d.zip"


def glove_vectors(words, path=GLOVE_ZIP, dim=300):
    """Citește din arhivă doar vectorii cuvintelor de care avem nevoie, fără să dezarhiveze 5,6 GB.

    Dacă un cuvânt apare de două ori în fișier, se păstrează prima apariție, ca în gensim
    (pe care neural-nlp îl folosește prin KeyedVectors).
    """
    import io
    import zipfile
    need, vecs = set(words), {}
    with zipfile.ZipFile(path) as z:
        with z.open(z.namelist()[0]) as f:
            for line in io.TextIOWrapper(f, encoding="utf-8", errors="replace"):
                word = line.split(" ", 1)[0]
                if word in need and word not in vecs:
                    parts = line.rstrip().split(" ")
                    if len(parts) == dim + 1:
                        vecs[word] = np.asarray(parts[1:], dtype=np.float32)
    return vecs


def glove_features(stim, path=GLOVE_ZIP):
    """Ca Glove / KeyedVectorModel din neural-nlp: sentence.split() (fără lowercase), vectorul
    zero pentru cuvintele care lipsesc (intră și ele în medie), media pe cuvinte."""
    sentences = stim["sentence"].tolist()
    words = [s.split() for s in sentences]
    vecs = glove_vectors({w for ws in words for w in ws}, path)
    zero = np.zeros(300, np.float32)
    X = np.stack([np.mean([vecs.get(w, zero) for w in ws], 0) for ws in words])
    n_words = sum(len(ws) for ws in words)
    n_oov = sum(w not in vecs for ws in words for w in ws)
    print(f"GloVe: {n_oov} din {n_words} cuvinte lipsesc din vocabular ({n_oov / n_words:.1%}), "
          f"{len({w for ws in words for w in ws} - set(vecs))} cuvinte distincte")
    return {"projection": X}


def sentence_length_features(stim):
    """Ca SentenceLength din neural-nlp: numărul de cuvinte, len(sentence.split(' '))."""
    return {"sentence-length": np.array([[len(s.split(" "))] for s in stim["sentence"]], float)}


def control_features_table(stim):
    """Varianta noastră: lungimea propoziției și poziția ei în pasaj (Feghhi et al. 2024)."""
    from voxel_semantics import control_features
    return {"length+position": control_features(stim["sentence"].tolist(), stim["passage"].to_numpy())}


STATIC_MODELS = {"glove": glove_features, "sentence-length": sentence_length_features,
                 "control": control_features_table}


def extract_static(name, context="topic"):
    """Modelele fără context: păstrăm sufixul _<context> doar ca toate fișierele să fie numite la fel."""
    stim = load_stimuli()
    return save_features(name, context, stim, STATIC_MODELS[name](stim))


def load_features(path):
    """-> (stimulus_id, lista straturilor, dicționar strat -> matrice 627 x d)."""
    z = np.load(path)
    layers = list(z["layers"])
    return z["stimulus_id"], layers, {l: z[f"X_{i}"] for i, l in enumerate(layers)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                    help="gpt2 | gpt2-untrained | bert-base-uncased | bert-base-uncased-untrained | "
                         "glove | sentence-length | control")
    ap.add_argument("--context", default="topic", choices=["topic", "passage", "none"])
    ap.add_argument("--seed", type=int, default=0, help="seed pentru modelele neantrenate")
    ap.add_argument("--init", default="legacy", choices=["legacy", "modern"],
                    help="initializarea modelelor neantrenate (legacy = ca in neural-nlp)")
    ap.add_argument("--tag", default="", help="sufix in numele fisierului, ex. -seed1")
    args = ap.parse_args()
    if args.model in STATIC_MODELS:
        extract_static(args.model, args.context)
    else:
        extract(args.model, args.context, args.seed, args.init, args.tag)
