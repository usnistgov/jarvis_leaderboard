# tukist_cgcnn_alignn2_ens

JARVIS-DFT `dft_3d` benchmark submission: `formation_energy_peratom`.

- Prediction: 0.7 × ALIGNN2-kNN-LB pretrained + 0.3 × our CGCNN v2b on the 4,698/5,572 test IDs covered by our feature pipeline; the remaining 874 IDs use the ALIGNN2 prediction.
- Blend weight 0.3 was selected on a clean 234-structure holdout unseen by both models (our held-out validation ∩ official ALIGNN2 validation): validation MAE 0.0241 vs 0.0279 (ALIGNN2 alone) and 0.0372 (CGCNN alone).
- Official test labels were used only for the final evaluation. Our CGCNN was trained with all official test IDs excluded.
- Full 5,572 test MAE: 0.02602 eV/atom. Details in `metadata.json`.
