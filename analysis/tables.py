"""Summary tables from the run-level results in results/*.csv.

    python analysis/tables.py            # writes tables/*.csv and prints the summaries

Benchmarks (CEC2017 30-D and 50-D, CEC2022 10-D and 20-D): comparison of RQCSO with nine algorithms, ablation of the
rival test, sensitivity to rho, and the rank of RQCSO among the baselines for every rho. Rule problem: comparison,
sensitivity to rho, and the best rules on the other network. For every benchmark study, the mean fitness per function
is written as well.
Statistics: per function or instance, Wilcoxon rank-sum test (alpha = 0.05) of the reference against each algorithm;
Friedman test and mean ranks of the means; Wilcoxon signed-rank test of the means across functions or instances, with
Holm's correction.
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, ranksums, wilcoxon

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "tables")
CASES = [("cec2017", 30), ("cec2017", 50), ("cec2022", 10), ("cec2022", 20)]
BASE = ["GA", "DE", "PSO", "L-SHADE", "jSO", "NL-SHADE-LBC", "CSO", "MCSO", "DMCACSO"]
ABL = ["CSO", "RQCSO-start0", "RQCSO-start0-matched", "RQCSO-start0.25", "RQCSO-start0.75", "RQCSO-random",
       "RQCSO-best", "RQCSO"]
RHOS = ["0.1", "0.2", "0.3", "0.5", "0.7", "1.0", "1.5", "2.0"]
SENS = ["CSO"] + [f"RQCSO-rho{r}" for r in RHOS]
INST = [f"{n}_d{d}_{o}" for n in ("LSS", "ACRIN") for d in (0, 1, 2) for o in ("all", "significant")]


def compare(algos, data, ref):
    """data[problem][algorithm] = values of the 30 runs. Returns means, mean ranks, +/=/- of ref, Friedman p, Holm p."""
    probs = list(data)
    means = np.array([[np.mean(data[f][a]) for a in algos] for f in probs])
    ranks = np.array([pd.Series(r).rank().to_numpy() for r in means]).mean(axis=0)
    sig = {}
    for a in algos:
        if a == ref:
            continue
        c = [0, 0, 0]
        for f in probs:
            u, v = data[f][ref], data[f][a]
            p = 1.0 if np.all(np.r_[u, v] == u[0]) else ranksums(u, v).pvalue
            c[1 if p >= 0.05 else (0 if np.mean(u) < np.mean(v) else 2)] += 1
        sig[a] = c
    fr = friedmanchisquare(*[means[:, j] for j in range(len(algos))]).pvalue
    iref = algos.index(ref)
    pw = {a: (wilcoxon(means[:, iref], means[:, j]).pvalue if np.any(means[:, iref] != means[:, j]) else 1.0)
          for j, a in enumerate(algos) if a != ref}
    holm, run = {}, 0.0
    for k, a in enumerate(sorted(pw, key=pw.get)):
        run = max(run, min(1.0, pw[a] * (len(pw) - k)))
        holm[a] = run
    return means, ranks, sig, fr, holm


def summary(name, algos, ref, out):
    ranks, sig, holm, fr = out[1], out[2], out[4], out[3]
    rows = [{"algorithm": a, "mean_rank": round(float(r), 3),
             "better/equal/worse": "--" if a == ref else "/".join(map(str, sig[a])),
             "holm_p": "--" if a == ref else round(float(holm[a]), 3)} for a, r in zip(algos, ranks)]
    print(f"\n{name}  (Friedman p = {fr:.2g}; reference {ref})")
    print(pd.DataFrame(rows).to_string(index=False))
    return rows


def cec_study(cec, algos, ref, tag, title):
    allrows = []
    for suite, d in CASES:
        sub = cec[(cec.suite == suite) & (cec.dim == d)]
        data = {f: {a: g[g.algorithm == a].sort_values("seed").best_f.to_numpy() for a in algos}
                for f, g in sub[sub.algorithm.isin(algos)].groupby("function")}
        for f in data:
            for a in algos:
                assert len(data[f][a]) == 30, (suite, d, f, a)
        out = compare(algos, data, ref)
        for r in summary(f"{title}: {d}-D {suite.upper()}", algos, ref, out):
            allrows.append({"case": f"{d}-D {suite.upper()}", **r})
        pd.DataFrame(out[0], index=list(data), columns=algos).rename_axis("function").to_csv(
            os.path.join(OUT, f"{tag}_{suite}_D{d}_mean.csv"))
    pd.DataFrame(allrows).to_csv(os.path.join(OUT, f"{tag}_summary.csv"), index=False)


def main():
    os.makedirs(OUT, exist_ok=True)
    cec = pd.read_csv(os.path.join(ROOT, "results", "cec_runs.csv"), float_precision="round_trip")
    rq = cec[(cec.algorithm == "RQCSO") & (cec.study == "comparison")].assign(algorithm="RQCSO-rho0.7")
    cec = pd.concat([cec, rq])

    cec_study(cec, BASE + ["RQCSO"], "RQCSO", "cec_comparison", "Comparison")
    cec_study(cec, ABL, "RQCSO", "cec_ablation", "Ablation")
    cec_study(cec, SENS, "RQCSO-rho0.7", "cec_sensitivity", "Sensitivity to rho")

    # mean rank and place of RQCSO with each rho among itself and the eight baselines other than CSO
    rows = []
    for suite, d in CASES:
        sub = cec[(cec.suite == suite) & (cec.dim == d)]
        row = {"case": f"{d}-D {suite.upper()}"}
        for r in ["0"] + RHOS:
            a = "CSO" if r == "0" else f"RQCSO-rho{r}"
            algos = [b for b in BASE if b != "CSO"] + [a]
            means = sub[sub.algorithm.isin(algos)].groupby(["function", "algorithm"]).best_f.mean().unstack()[algos]
            rk = means.rank(axis=1).mean(axis=0)
            row[f"rho={r}"] = f"{rk[a]:.3f} ({int((rk < rk[a] - 1e-12).sum()) + 1})"
        rows.append(row)
    print("\nRank of RQCSO among the baselines for every rho\n" + pd.DataFrame(rows).to_string(index=False))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "cec_rho_rank.csv"), index=False)

    # rule problem: tests on the objective, displayed values in percent
    ru = pd.read_csv(os.path.join(ROOT, "results", "rule_runs.csv"), float_precision="round_trip")
    rq = ru[(ru.algorithm == "RQCSO") & (ru.study == "comparison")].assign(algorithm="RQCSO-rho0.7")
    ru = pd.concat([ru, rq])
    for tag, algos, ref in (("rules_comparison", BASE + ["RQCSO"], "RQCSO"), ("rules_sensitivity", SENS, "RQCSO-rho0.7")):
        data = {i: {a: ru[(ru.instance == i) & (ru.algorithm == a)].sort_values("seed").best_f.to_numpy()
                    for a in algos} for i in INST}
        out = compare(algos, data, ref)
        rows = summary(f"{tag}: rule problem", algos, ref, out)
        pd.DataFrame(rows).to_csv(os.path.join(OUT, f"{tag}_summary.csv"), index=False)
        fpr = ru[ru.algorithm.isin(algos)].groupby(["instance", "algorithm"]).dev_fpr.mean().unstack()[algos] * 100
        fpr.loc[INST].round(3).to_csv(os.path.join(OUT, f"{tag}_dev_fpr_percent.csv"))
    other_rows = []
    for i in INST:
        g = ru[(ru.instance == i) & (ru.study == "comparison")]
        ref = g.iloc[0]
        row = {"instance": i, "v2022 FPR / sens.": f"{100 * ref.test_ref_fpr:.3f} / {100 * ref.test_ref_sens:.3f}"}
        for a in ("CSO", "MCSO", "DMCACSO", "jSO", "RQCSO"):
            h = g[g.algorithm == a]
            row[a] = f"{100 * h.test_fpr.mean():.3f} / {100 * h.test_sens.mean():.3f}"
        other_rows.append(row)
    print("\nBest rules on the other network: false-positive rate / sensitivity (%)\n" + pd.DataFrame(other_rows).to_string(index=False))
    pd.DataFrame(other_rows).to_csv(os.path.join(OUT, "rules_other_network.csv"), index=False)


if __name__ == "__main__":
    main()
