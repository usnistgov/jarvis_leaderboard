"""hMOF max CO2: stage 'val' = fit on TRAIN, report VAL (selection). stage 'test' = refit on TRAIN+VAL with the frozen recipe,
predict TEST, write the leaderboard-format csv and score it ONCE. The test labels are read only in stage 'test', after fitting."""
import sys, json, zipfile, numpy as np, time, lightgbm as lgb
stage = sys.argv[1]
D = np.load("hmof_struct.npz"); ids = D["ids"]; pos = {k: i for i, k in enumerate(ids.tolist())}
ia, ib = np.load("idx_a.npy"), np.load("idx_b.npy"); Fa, Fb = np.load("f_a.npy"), np.load("f_b.npy")
X = np.full((len(ids), Fa.shape[1]), np.nan, np.float32); X[ia] = Fa; X[ib] = Fb
s = json.loads(zipfile.ZipFile("hmof_max_co2_adsp.json.zip").read("hmof_max_co2_adsp.json"))
rows = lambda k: np.array([pos[x] for x in s[k]]); lab = lambda k: np.array([float(v) for v in s[k].values()])
RECIPE = [("huber", 0, 3500), ("huber", 1, 3500), ("l2", 0, 4000)]          # (objective, seed, trees) — trees picked on VAL
def fit(obj, seed, n, A, y):
    return lgb.LGBMRegressor(objective=obj, n_estimators=n, learning_rate=0.05, num_leaves=127, min_child_samples=10, subsample=0.8,
                             subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0, n_jobs=2, verbose=-1, random_state=seed).fit(A, y)
t0 = time.time()
if stage == "val":
    A, y = X[rows("train")], lab("train"); B, yb = X[rows("val")], lab("val"); P = []
    for obj, seed, n in RECIPE:
        P.append(fit(obj, seed, n, A, y).predict(B)); print(obj, seed, "VAL MAE", round(np.abs(P[-1] - yb).mean(), 4), "blend so far", round(np.abs(np.mean(P, 0) - yb).mean(), 4), round(time.time() - t0), flush=True)
    p = np.clip(np.mean(P, 0), 0, None); print("RESULT VAL blend MAE", round(np.abs(p - yb).mean(), 4), flush=True)
else:
    A = np.vstack([X[rows("train")], X[rows("val")]]); y = np.r_[lab("train"), lab("val")]; B = X[rows("test")]
    p = np.clip(np.mean([fit(o, sd, n, A, y).predict(B) for o, sd, n in RECIPE], 0), 0, None)
    out = "AI-SinglePropertyPrediction-max_co2_adsp-hmof-test-mae.csv"
    with open(out, "w") as f:
        f.write("id,prediction\n"); [f.write(f"{k},{v:.6f}\n") for k, v in zip(s["test"].keys(), p)]
    if stage == "predict": print("csv written", len(p)); sys.exit(0)
    yt = lab("test"); print("RESULT TEST MAE", round(np.abs(p - yt).mean(), 4), "n", len(yt), "sec", round(time.time() - t0), flush=True)
