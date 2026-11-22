# DL4STG PA3 — AI651 Assignment 3 — LargeST-SD traffic forecasting

Spatio-temporal forecasting on the San Diego subset of LargeST (716 sensors, 2020–2021, 15-minute flow). Questions 1 and 2 are self-contained numerical checks. Questions 3–7 train one temporal encoder with four graph settings: none, fixed road distance, learned adjacency, and a hybrid of the two.

## Data

The California files are not stored in this repository. Place these archives in `data/raw/`:

- `ca_meta.zip`
- `ca_rn_adj.npy.zip`
- `ca_his_raw_2020.h5.zip`
- `ca_his_raw_2021.h5.zip`

`ca_meta`, `ca_rn_adj`, and the 2020 flow file used here come from the Hugging Face copy of the LargeST files published with OpenCity (`hkuds/OpenCity-dataset`). The 2021 file is part of the official LargeST release on Kaggle (`liuxu77/largest`). `prepare_data.py` unzips them, keeps PeMS District 11, and resamples.

## Reproduce

```bash
pip install -r requirements.txt
python q1_messages.py
python q2_direction.py
python prepare_data.py
python train.py
python analyze.py
python eval_live.py
```

`train.py` fits all four models with seed 2026. Use `python train.py --only fixed` to run one graph, or `--epochs 1` for a shape check.

Training statistics are computed on 2020 only. Validation is January–March 2021. Testing is April–December 2021. Windows never cross those boundaries. Reported MAE and RMSE are in vehicles per 15 minutes.

Training ran on the CPU only (Intel Core i5-14400F, 31.8 GB RAM); `analyze.py` needs `scipy`.

## Layout

- `q1_messages.py`, `q2_direction.py` — analytical checks and the ring-road figure
- `prepare_data.py` — San Diego extract, 15-minute aggregation, graph diagnostics
- `model.py` — temporal convolution, one graph convolution, linear forecast head
- `train.py` — shared training protocol for the four adjacency settings
- `analyze.py` — learned-graph comparison and forecast plots
- `eval_live.py` — re-scores the checkpoints with and without the 43 sensors that have no readings in 2021

- `DL4STG_PA3.ipynb` — executed notebook (all cells run, outputs saved): Q1–Q2 live, Q3–Q6 from the prepared data, saved metrics and checkpoints
- `report.pdf` — the submitted report
