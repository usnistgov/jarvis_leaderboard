# poregrid_lgbm — JARVIS-Leaderboard `hmof` CO2 Adsorption

Structure-derived 3D pore-grid geometric & chemical descriptor LightGBM models for the NIST JARVIS `hmof` dataset (137,652 Metal-Organic Frameworks; exact 13,765-MOF test split).

## Results (Official Test Split, 13,765 MOFs)
- `AI-SinglePropertyPrediction-max_co2_adsp-hmof-test-mae.csv.zip`: **0.39576 MAE** (0 NaNs)
- `AI-SinglePropertyPrediction-min_co2_adsp-hmof-test-mae.csv.zip`: **0.03189 MAE** (0 NaNs)

## Method
- Pure structure-derived 3D pore-grid geometric and elemental chemistry features computed solely from CIF atomic coordinates and lattice vectors (`gl_hmof_parse.py`, `gl_hmof_feats.py`).
- Zero external pretraining and zero sibling-target features (`max_co2_adsp` and `min_co2_adsp` are modeled independently).
- Trained with LightGBM using exact JARVIS `hmof` train/val/test split indices (`gl_hmof_final.py`, `gl_hmof_min_final.py`).

## Reproduction
Set `HMOF_DATA_DIR` to the directory containing the JARVIS `hmof` data split (default `./data`) and run:
```bash
bash run.sh
```
