# poregrid_lgbm — staged locally, NOT submitted (needs the owner's YES)
Task: JARVIS-Leaderboard AI / SinglePropertyPrediction / hmof_max_co2_adsp (test MAE, mol/kg).
Result: test MAE 0.3958 (n = 13,765) vs current #1 matminer_xgboost 0.4622. Self-scored once against the public test labels
(pre-registered in STATUS.md before the run); validation MAE of the same recipe fit on train only: 0.3983.
Checks done 2026-12-15 12:08Z: the benchmark json.zip is byte-identical in usnistgov/jarvis_leaderboard and atomgptlab/jarvis_leaderboard
(sha256 fcd98de1d09ef093674c...); the csv has header `id,prediction`, 13,765 rows, IDs equal to the benchmark test keys in the same order, no duplicates.
Inputs: crystal structure only. Features are computed by us (grid void fractions for 6 probe radii, pore-size quantiles, a Lennard-Jones
CO2-probe energy grid with UFF parameters, accessible surface area, density, composition). The lcd / pld / void_fraction / surface-area /
isotherm fields stored in the hMOF records are discarded at parse time and never used.
Scripts are path-relative (12:22Z). Open before a PR: fill the TO_BE_SET_BY_OWNER fields; decide the target repo — the CEO names
usnistgov/jarvis_leaderboard, but the 10:15Z scout found that repo inactive since Mar 2025 and the atomgptlab fork still merging.
