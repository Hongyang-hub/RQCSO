<div align="center">

# RQCSO

**Red Queen Competitive Swarm Optimizer with an Escalating Rival Test**

A drop-in extension of the competitive swarm optimizer that makes the winners of the pairwise competitions keep improving, with one added parameter.

![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![NumPy](https://img.shields.io/badge/numpy-1.26-orange)
![Benchmarks](https://img.shields.io/badge/benchmarks-CEC2017%20%7C%20CEC2022-green)
![Version](https://img.shields.io/badge/version-1.1-lightgrey)

[Features](#features) •
[Installation](#installation) •
[Quick start](#quick-start) •
[How it works](#how-it-works) •
[Reproducing the experiments](#reproducing-the-experiments) •
[Results](#results) •
[Project layout](#project-layout)

</div>

---

## Features

- **Small and dependency-light.** RQCSO is a single NumPy file, `rqcso/rqcso.py`, of about 120 lines.
- **One added parameter.** Besides the parameter `phi` of the competitive swarm optimizer (CSO), RQCSO adds only `rho`. With `rho = 0` it is exactly CSO.
- **Exact budgets.** Every run of every algorithm uses exactly `max_fes` evaluations.
- **Nine baselines included.** GA, DE and PSO from mealpy, ports of the original source codes of L-SHADE, jSO and NL-SHADE-LBC, and CSO, MCSO and DMCACSO, all with the same interface.
- **Two benchmark suites.** The official C/C++ code of CEC2017 and CEC2022 is wrapped through `ctypes`. The CEC2022 file differs from the official one only in what a Linux shared library needs: the Windows header is removed, the global variables are defined in the file and a C entry point is added.
- **A real constrained problem.** The design of positive-screen rules for lung cancer screening on the open data of the National Lung Screening Trial (NLST), with Lung-RADS v2022 as the comparator.
- **Fully reproducible.** Fixed seeds, the result of every run in two CSV files, a script that rebuilds these files from new runs, and scripts that compute every summary table from them.

## Installation

Python 3.11 or 3.12 on Linux:

```bash
pip install -r requirements.txt
```

To use only RQCSO on your own problems, NumPy is enough.

The benchmarks need the official CEC test functions, compiled once:

```bash
# copy the input_data folders of the official CEC2017 and CEC2022 code into
#   benchmarks/CEC2017/input_data and benchmarks/CEC2022/input_data
sh benchmarks/build.sh
```

The rule problem needs the NLST clinical tables. They are public under CC BY 4.0 and are downloaded from the NCI Imaging Data Commons, release v25, without an account:

```bash
python experiments/fetch_nlst.py
```

## Quick start

Any object with `dim`, `lb`, `ub`, an evaluation counter `n_evals` and a method `evaluate(x)` can be optimized. Run from the repository root:

```python
import numpy as np
from rqcso import optimize


class Rastrigin:
    def __init__(self, dim=30):
        self.dim = dim
        self.lb = np.full(dim, -5.12)
        self.ub = np.full(dim, 5.12)
        self.n_evals = 0

    def evaluate(self, x):
        self.n_evals += 1
        return float(10 * self.dim + np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x)))


problem = Rastrigin(dim=30)
result = optimize(problem, max_fes=30_000, seed=1)   # population 100, phi = 0.1, rho = 0.7

print(result.best_f, problem.n_evals)                # best fitness, exactly 30000 evaluations
print(result.n_challenge, result.n_accepted)         # rival trials and accepted trials
```

`result` also holds `best_x` and the convergence history in `history_fes` and `history_best_f`. Pass `rho=0` to run plain CSO with the same random stream.

## How it works

In every generation, CSO splits the swarm into random pairs. The winner of each pair passes unchanged, and the loser learns from the winner and the swarm mean:

$$v_l \leftarrow r_1 \circ v_l + r_2 \circ (x_w - x_l) + \varphi\, r_3 \circ (\bar{x} - x_l), \qquad x_l \leftarrow x_l + v_l .$$

The winners never move, so the best particles improve only when a loser overtakes them. RQCSO adds an **escalating rival test** in the second half of the run:

1. **Score.** Each winner gets the score $m_w / (1 + s_w)$. Here $m_w$ is its fitness margin over its opponent, normalized by the fitness range of the swarm, and $s_w$ is its number of consecutive wins.
2. **Quota.** From half of the budget on, the $q(t)$ winners with the smallest scores are challenged. $q(t)$ grows linearly with the evaluations used, with a slope set by `rho`, until every winner is challenged.
3. **Trial.** A challenged winner generates
   $$u = x_w + r \circ (x_{\mathrm{best}} - x_w) + \beta\,(x_a - x_b)$$
   and keeps it only if it is better. This costs one evaluation, and the elitist acceptance never makes a winner worse.

The first half of the run is therefore exactly CSO. The second half spends a growing share of the evaluations on refining winners.

| Parameter | Default | Meaning |
|---|---|---|
| `pop_size` | 100 | swarm size; an odd size is rounded up to an even one |
| `phi` | 0.1 | weight of the swarm mean in the loser update, as in CSO |
| `rho` | 0.7 | growth of the rival-test quota; `rho = 0` gives CSO |

## Reproducing the experiments

Every algorithm is registered in `experiments/algorithms.py` under the name used in `results/`. Run k = 0, ..., 29 uses the seed `2026 + 829 k` for every algorithm.

**Benchmarks.** The suites are CEC2017 at 30 and 50 dimensions and CEC2022 at 10 and 20 dimensions, with a budget of 1000 × D evaluations and 30 runs:

```bash
python experiments/run_cec.py --algo RQCSO --suite cec2017 --batch --n-proc 8 --out runs/cec
python experiments/run_cec.py --algo RQCSO --suite cec2022 --batch --n-proc 8 --out runs/cec

# a single run
python experiments/run_cec.py --algo jSO --suite cec2022 --func 1 --dim 10 --run-index 0 --out runs/cec
```

**Rule problem.** There are 12 instances, with a budget of 5,000 evaluations and 30 runs:

```bash
python experiments/run_rules.py --algos RQCSO,CSO,DE --seeds 30 --n-proc 8 --out runs/rules
```

**Collecting the runs.** Every run writes one `.npz` file. This command gathers them into the two run-level tables that the analysis scripts read:

```bash
python experiments/collect.py --cec runs/cec --rules runs/rules --out results
```

On the rule problem, the population is 50 for every algorithm except the adaptive DE variants, which keep their own initial sizes, and MCSO, which uses 48.

<details>
<summary><b>Registered algorithms and settings</b></summary>

| Name | Setting |
|---|---|
| `RQCSO` | population 100, phi = 0.1, rho = 0.7, test from half of the budget |
| `CSO` | population 100, phi = 0.1 |
| `MCSO` | population 99, phi1 = 0.1, phi2 = 0.2 |
| `DMCACSO` | population 100, phi1 = phi2 = phi3 = 0.3, T1 = 1000, M in {3, 4, 5}; M in {3, 4} at population 50 |
| `L-SHADE` | population 18D to 4, H = 6, archive rate 2.6, p = 0.11, initial memories M_F = M_CR = 0.5 |
| `jSO` | population round(25 ln(D) sqrt(D)) to 4, H = 5, archive rate 1, p from 0.25 to 0.125, initial memories M_F = 0.3, M_CR = 0.8, fixed memory entry 0.9 |
| `NL-SHADE-LBC` | population 23D to 4, H = 20D, archive rate 1, initial memories M_F = 0.5, M_CR = 0.9 |
| `GA` | mealpy 3.0.3, population 100, crossover rate 0.95, mutation rate 0.025, tournament selection, uniform crossover |
| `DE` | mealpy 3.0.3, population 100, DE/rand/1/bin, F = 0.5, CR = 0.9 |
| `PSO` | mealpy 3.0.3, population 100, w = 0.729, c1 = c2 = 1.49445 |
| `RQCSO-start0`, `RQCSO-start0.25`, `RQCSO-start0.75` | rival test from 0, 0.25 and 0.75 of the budget |
| `RQCSO-start0-matched` | rival test from the start with rho = 0.22, about the number of winner trials of RQCSO |
| `RQCSO-random`, `RQCSO-best` | challenged winners drawn at random, or the best winners |
| `RQCSO-rho<r>` | rho = 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0 |

</details>

## Results

The result of every run is stored in `results/`, so the summaries can be checked without rerunning anything.

| File | Rows | Columns |
|---|---|---|
| `results/cec_runs.csv` | one per run on the benchmarks | `study`, `algorithm`, `suite`, `dim`, `function`, `seed`, `best_f` |
| `results/rule_runs.csv` | one per run on the rule problem | `study`, `algorithm`, `instance`, `seed`, `best_f`, `dev_fpr`, `dev_sens`, `feasible`, `length`, `test_fpr`, `test_sens`, `test_ref_fpr`, `test_ref_sens`, `best_f_at_1000` to `best_f_at_5000`, `rule` |

Notes on the columns:

- `study` is one of `comparison`, `ablation` or `sensitivity`. The comparison runs of RQCSO and CSO also serve the ablation and the sensitivity analysis, with rho = 0.7 and rho = 0.
- `best_f` is the best fitness found.
- `instance` combines the network, the margin in percentage points and the outcome, for example `LSS_d1_all`.
- `dev_*` refers to the network the rule was optimized on, and `test_*` to the other network. `test_ref_*` gives Lung-RADS v2022 on the other network.
- `rule` holds the best rule in JSON.

The summary tables are computed by four scripts:

| Output | Command |
|---|---|
| Benchmarks: comparison, ablation, sensitivity to rho, rank of RQCSO among the baselines for every rho, mean fitness per function. Rule problem: comparison, sensitivity to rho, best rules on the other network | `python analysis/tables.py` |
| Screens of the two networks and an example rule found by RQCSO | `python analysis/data_and_example.py` |
| Lung-RADS v2022 on the NLST data and the screens affected by each approximation | `python analysis/lungrads_mapping.py` |
| Confusion counts and participant-cluster bootstrap intervals of the selected rules | `python analysis/bootstrap_rules.py` |

The scripts write to `tables/`. `analysis/tables.py` needs only `results/`, and the other three also need the NLST tables.

The statistics are computed as follows:

- **Per function or instance:** a Wilcoxon rank-sum test at alpha = 0.05 compares the reference algorithm with each other algorithm.
- **Across functions or instances:** the Friedman test and the mean ranks use the mean results. The Wilcoxon signed-rank test of the means is corrected by Holm's procedure.
- **On the rule problem:** the tests use the objective, and the tables show the false-positive rate.

## The rule problem

A rule consists of up to eight clauses in the format of Lung-RADS. Each clause sets a screening round, a nodule status, the attenuations it applies to, a size threshold and an optional condition. A screen is called positive if any clause fires. The objective is the false-positive rate. It is minimized subject to a sensitivity at least that of Lung-RADS v2022 plus a margin, on one of the two NLST screening networks, LSS or ACRIN. The other network is kept for evaluation. The encoding, the objective and the comparator are in `nlst_soo/` and `rules/comparators/lungrads_v2022.json`.

<details>
<summary><b>Data selection</b></summary>

`nlst_soo/data.py` builds the data from the NLST tables of the CT arm. The rules are as follows:

* **Screens.** A screen is a completed screen of a participant in one of the three rounds, with a screen result code from 1 to 6.
* **Cancer screens.** The first lung cancer of a participant is attributed to the last completed screen before diagnosis. That screen is a cancer screen when the diagnosis falls before the next completed screen, or within 365 days when there is none.
* **Clinically significant cancers.** These exclude bronchioloalveolar carcinoma, ICD-O-3 codes 8250 to 8254.
* **Nodules.** Nodules are the abnormalities with code 51, non-calcified nodules or masses of 4 mm or more, joined to their comparison record of the same screen.
* **Nodule size.** The size is the mean of the longest and the perpendicular diameter, or the longest diameter when the perpendicular one is missing.
* **Missing values:**
  * nodules without a recorded longest diameter are excluded;
  * a nodule without a recorded attenuation is treated as solid;
  * a follow-up nodule without a comparison record is treated as pre-existing;
  * growth that could not be assessed and a suspicious change of attenuation count as growth.
* **Fixed positives.** A screen that the NLST called positive without a measured nodule is positive under every rule.
* **Networks.** The networks are LSS and ACRIN, identified by the first digit of the participant identifier.

</details>

## Project layout

```
rqcso-code/
├── rqcso/                 RQCSO and the shared result container, random generator and bound handling
├── baselines/             CSO, MCSO, DMCACSO, the SHADE family and the mealpy wrappers
├── experiments/           algorithm registry, CEC wrappers, rule problem, run and collect scripts, NLST download
├── nlst_soo/              screens and nodules from the NLST tables, rule language and evaluation
├── rules/comparators/     Lung-RADS v2022 on the NLST variables
├── benchmarks/            official CEC2017 and CEC2022 code and the build script
├── analysis/              summary tables from results/ and the NLST data
├── results/               cec_runs.csv and rule_runs.csv, one row per run
└── requirements.txt
```

## Acknowledgments

The CEC2017 and CEC2022 test functions are the official codes of the competition organizers. The ports of L-SHADE, jSO and NL-SHADE-LBC follow the source codes released by their authors, and GA, DE and PSO come from [mealpy](https://github.com/thieu1995/mealpy). The NLST data are provided by the National Cancer Institute through the Imaging Data Commons.
