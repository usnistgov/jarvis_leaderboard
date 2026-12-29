# Reproduction notes (Tukist / formation_energy_peratom)
# 1) Official ALIGNN2-kNN-LB pretrained weights: figshare article 34875336, file 70945629.
# 2) Our CGCNN v2b model / feature pipeline: https://github.com/Tukist (ai4s-jarvis).
#    Trained on JARVIS-DFT 3D (huggingface colabfit/JARVIS_DFT_3D_12_12_2022) with all 5,572 official test IDs excluded.
# 3) Ensemble weight w=0.3 selected on the clean 234-ID common validation holdout (our held-out val ∩ official ALIGNN2 val).
# 4) Test predictions for all 5,572 official test IDs are in AI-SinglePropertyPrediction-formation_energy_peratom-dft_3d-test-mae.csv.zip.
