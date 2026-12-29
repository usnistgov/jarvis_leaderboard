# tukist_alignn2_schnet_ens

JARVIS-DFT `dft_3d` benchmark, `formation_energy_peratom` (MAE, eV/atom).

## Result

- Full official test set (5,572 structures): **test MAE = 0.02279 eV/atom** (previous submission: 0.02602).
- Prediction = **0.40 × ALIGNN2-kNN-LB (pretrained) + 0.15 × our CGCNN v2b + 0.35 × our SchNet (from scratch) + 0.10 × our XGBoost+RDF**, weights re-normalised over the models available for each test ID.
- Coverage: ALIGNN2 5,572; CGCNN 4,698; SchNet 4,698; XGBoost 4,701. The 871 IDs outside our feature coverage use ALIGNN2 only; 3 IDs use ALIGNN2 + XGBoost (weights re-normalised to 0.8 / 0.2).
- Blend weights were selected **only** on a clean 234-structure holdout (below); official test labels were used once, for the final MAE.

Validation (234 clean structures, MAE eV/atom):

| model | clean-val MAE |
| --- | --- |
| ALIGNN2-kNN-LB (pretrained) | 0.02795 |
| SchNet (ours, from scratch) | 0.02657 |
| CGCNN v2b (ours) | 0.03721 |
| XGBoost + RDF (ours) | 0.05007 |
| 0.7×ALIGNN2 + 0.3×CGCNN (previous submission) | 0.02408 |
| **0.40×ALIGNN2 + 0.15×CGCNN + 0.35×SchNet + 0.10×XGBoost** | **0.01981** |

Residual correlation on the 234 structures: ALIGNN2 vs CGCNN −0.105, ALIGNN2 vs SchNet −0.026, CGCNN vs SchNet 0.538, XGBoost vs others ≈ 0 — the three model families are weakly correlated, which is where the gain comes from.

## Data

- Structures: HuggingFace `colabfit/JARVIS_DFT_3D_12_12_2022`, file `co/co_0.parquet`, rows with `method == "DFT-OptB88vdW"`. Target formation energy per atom = `formation_energy / nsites` (checked: identical to official test targets, difference 0.0).
- 66,604 structures → 683,492 atoms, 8,194,519 edges (6 Å cutoff, up to 12 nearest periodic neighbours per atom; node = 92-dim element one-hot + 6 element properties; edge = 20 Gaussian RBF + d/6).
- Official test IDs: the 5,572 IDs in the official `AI-SinglePropertyPrediction-formation_energy_peratom-dft_3d-test-mae.csv`.

## Split (deterministic, seed 42)

```python
is_test = jid in official_test_ids            # 4,698 of our 66,604 graphs are official test IDs
non_test = np.where(~is_test)[0]              # 61,906
rng = np.random.default_rng(42)
rng.shuffle(non_test)
n_val = int(0.05 * len(non_test))             # 3,095
val_idx   = non_test[:n_val]                  # 3,095 held-out validation
train_idx = non_test[n_val:]                  # 58,811 training
```

- **All 5,572 official test IDs are excluded from training** (the 874 not present in our graphs are simply not covered).
- **Clean holdout for the blend weights:** intersection of our `val_idx` (3,095) with the official ALIGNN2 validation split (`ids_train_val_test.json` → `id_val`, 5,572 IDs) = **234 structures** that have targets and predictions from all models. Blend weights = grid search step 0.05 on the simplex, objective MAE, on these 234 only.
- CGCNN checkpoint selection used the full 3,095 held-out validation set (it includes these 234, i.e. the 234 were used for early stopping but never for gradient updates). SchNet early stopping used the other **2,861** validation IDs only, so the 234 never entered SchNet training or model selection.

## Models, random seeds and commands

Environment: Python 3.12, PyTorch 2.11+cu128, NumPy, pandas, pymatgen, xgboost 3.5; NVIDIA RTX 4060 Laptop 8 GB + CPU. All commands run from the project root `ai4s-jarvis/` with the project virtualenv.

```bash
# 0) features / graphs (deterministic from the public data)
python build_features.py        # Magpie composition + stoichiometry/valence/ion + structure + element fractions (291 cols)
python build_rdf_features.py    # RDF + coordination number (51 cols)
python build_global_feats.py    # 163 global descriptor features aligned to graph order
python build_graphs.py          # 66,604 graphs -> graphs_opt.npz

# 1) XGBoost + RDF, retrained excluding the 234 clean holdout and all test IDs
python xgb_clean_val.py         # random_state=42; inner early-stop split default_rng(42)
                                # n_estimators=1600, lr=0.05, max_depth=7, subsample=0.8,
                                # colsample_bytree=0.6, min_child_weight=3, lambda=1.0,
                                # objective=reg:absoluteerror, early_stopping_rounds=80, hist

# 2) CGCNN (same split, seed 42)
python train_cgcnn.py    --epochs 35 --lr 1e-3    # v1 no global features (val 0.0695 test subset)
python train_cgcnn_v2.py --epochs 60 --lr 1e-3    # v2 +163 global features
python train_cgcnn_v2b.py --epochs 40 --lr 2e-4   # v2b, initialised from cgcnn_v2_model.pt

# 3) SchNet (ours, trained from scratch; early stopping on the 2,861 val IDs outside the 234)
python train_schnet.py --epochs 50 --hidden 128 --layers 4

# 4) ALIGNN2-kNN-LB pretrained (figshare article 34875336, file 70945629)
#    released weights + released config.json (random_seed=123)
python alignn_val_predict.py    # validation predictions on the 234 shared IDs

# 5) blend weights on the 234 clean holdout (never looks at test labels)
python fit_ensemble4.py         # -> weights 0.40 / 0.15 / 0.35 / 0.10, val MAE 0.01981

# 6) build the submission csv (all 5,572 official test IDs)
python make_submission4.py
```

Random seeds / determinism:

- Data split: NumPy `np.random.default_rng(42)` (shuffle 61,906 non-test indices, first 5% = validation).
- XGBoost: `random_state=42`; the internal 5% early-stopping split is drawn with `np.random.default_rng(42)`; no clean-holdout or test targets are used.
- ALIGNN2: released pretrained weights and released `config.json` (`random_seed=123`); test predictions are the released `prediction_results_test_set.csv` from the same archive; validation predictions were computed from the same released weights.
- CGCNN / SchNet: split seed 42 as above. Weight initialisation and mini-batch order in the recorded runs were not explicitly seeded (PyTorch/NumPy default RNG), so bitwise reproduction needs the saved checkpoints (`cgcnn_v2b_model.pt` sha256 `67a0bd39…`, `schnet_fe_model.pt` sha256 `b881f02d…`, `graphs_opt.npz` sha256 `9bb3584e…`); CUDA kernels are not bitwise deterministic either. Re-running from scratch reproduces the same protocol and gives MAE within a few 1e-3 of the reported values.
- Code and checkpoints are available from the author (2590568618@qq.com; https://github.com/Tukist).

## Files

- `AI-SinglePropertyPrediction-formation_energy_peratom-dft_3d-test-mae.csv.zip` — predictions for all 5,572 official test IDs (columns `id,prediction`).
- `metadata.json` — model description, weights, seeds and notes.
- `run.sh` — the same reproduction commands in one place.
