# Nightwatch ECG

Minute-by-minute sleep apnea detection from the single-lead ECG in PhysioNet's
Apnea-ECG dataset. This small PyTorch project is for experimentation, not
clinical use.

## Setup and data

Install dependencies with `pip install -r requirements.txt`. Download the
Apnea-ECG Database from [PhysioNet](https://physionet.org/content/apnea-ecg/1.0.0/)
and put the record files (including their headers and `.apn` annotations) in
`data/raw/`. The recordings are sampled at 100 Hz. Preprocess selected record
IDs using a private salt:

```sh
python src/preprocess.py a01 a02 --salt "your-private-salt"
```

The script filters and normalizes each patient, writes one-minute windows and
labels under `data/processed/`, and uses salted SHA-256 IDs in output names.
Keep the salt private; it is not saved with the data.

## Experiments

* **Patient-level split:** train, validation, and test sets contain different
  patients, so windows from the same recording cannot leak across splits.
* **Model and optimizer comparison:** run `src/train_central.py` with
  `--model cnn|rnn|lstm|bilstm` and `--optimizer sgd|rmsprop|adam`. It reports
  accuracy, precision, recall, F1, ROC-AUC, and a validation sensitivity /
  false-alarm operating point. For example:
  `python src/train_central.py --model bilstm --optimizer adam`.
* **Three-clinic federated simulation:** `python src/train_federated.py`
  keeps each patient's data in one of three prevalence-skewed clients and
  averages only model state dictionaries. Add `--use_dp` to enable Opacus
  DP-SGD clipping and noise.

The dataset has only 70 recordings, so results are limited and may not
generalize. This software is not a diagnostic tool.
