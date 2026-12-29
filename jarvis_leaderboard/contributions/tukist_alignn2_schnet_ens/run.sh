# Reproduction notes — Tukist / formation_energy_peratom / tukist_alignn2_schnet_ens
#
# Prediction = 0.40 * ALIGNN2-kNN-LB (pretrained, figshare 34875336 file 70945629)
#            + 0.15 * our CGCNN v2b
#            + 0.35 * our SchNet (from scratch)
#            + 0.10 * our XGBoost + RDF
# Weights re-normalised over the components available for each test ID.
# Full official test set (5,572 structures): test MAE = 0.02279 eV/atom.
#
# Split (deterministic, NumPy default_rng(42)):
#   is_test  = jid in official 5,572 test IDs (4,698 of our 66,604 graphs)
#   non_test = 61,906 indices; rng=np.random.default_rng(42); rng.shuffle(non_test)
#   n_val    = int(0.05 * 61906) = 3,095; val = non_test[:3095]; train = non_test[3095:] (58,811)
#   clean 234-structure holdout = our val (3,095) ∩ official ALIGNN2 id_val (5,572 IDs)
#   All 5,572 official test IDs excluded from training.
#
# Blend weights were selected on the 234 clean-holdout structures only
# (grid step 0.05 on the simplex, MAE objective): val MAE 0.01981.
# Official test labels were used once, for the final MAE.
#
# Commands (from project root ai4s-jarvis/ with the project virtualenv):
#   python build_features.py
#   python build_rdf_features.py
#   python build_global_feats.py
#   python build_graphs.py
#   python xgb_clean_val.py                       # random_state=42, inner split rng=42
#   python train_cgcnn.py    --epochs 35 --lr 1e-3
#   python train_cgcnn_v2.py --epochs 60 --lr 1e-3
#   python train_cgcnn_v2b.py --epochs 40 --lr 2e-4
#   python train_schnet.py --epochs 50 --hidden 128 --layers 4
#   python alignn_val_predict.py                  # ALIGNN2 released weights, config random_seed=123
#   python fit_ensemble4.py                       # weights 0.40/0.15/0.35/0.10, val MAE 0.01981
#   python make_submission4.py                    # writes the csv.zip for all 5,572 test IDs
#
# Seeds: split default_rng(42); XGBoost random_state=42 + inner split default_rng(42);
# ALIGNN2 released config random_seed=123; CGCNN/SchNet split seed 42, training RNG not
# explicitly seeded in the recorded runs (checkpoints: cgcnn_v2b_model.pt sha256 67a0bd39…,
# schnet_fe_model.pt sha256 b881f02d…).
