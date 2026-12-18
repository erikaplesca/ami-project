# Data

Raw data is not committed. To download Pereira2018 (35.6 MB, SHA1-checked) into `data/raw/` and print its structure:

```bash
python src/voxel_semantics.py --data-summary
```

`load_pereira()` in `src/voxel_semantics.py` downloads the Brain-Score Language file directly over HTTP, because `brainscore_language.load_dataset("Pereira2018.language")` (v2.3.1) fails with an S3 error. It returns one dict per participant. Passages are identified by `experiment + passage_index` (168 passages). Voxels with missing values in a participant's sentences are dropped (0–42 per participant).

Source: Pereira et al. (2018), Nature Communications, https://www.nature.com/articles/s41467-018-03068-4
Original data: https://web.mit.edu/evlab//sites/default/files/documents/index2.html
