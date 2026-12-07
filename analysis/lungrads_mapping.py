"""Mapping of Lung-RADS v2022 (category 3 or higher) onto the NLST variables, and the screens affected by each
approximation of the implemented comparator (rules/comparators/lungrads_v2022.json).

For every approximation, the comparator is re-evaluated under the alternative reading of the data, and the number of
screens whose call changes, the cancer screens among them, and the sensitivity / false-positive rate of the comparator
are reported per network.

    python analysis/lungrads_mapping.py   ->  tables/lungrads_mapping.json and a printed summary
Needs the NLST tables (python experiments/fetch_nlst.py).
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from nlst_soo.data import load, SOLID, PART, GGO          # noqa: E402
from nlst_soo.rules import Evaluator, load_rule            # noqa: E402

V2022 = load_rule(os.path.join(ROOT, "rules", "comparators", "lungrads_v2022.json"))


def rates(pos, case, keep):
    c, p = case[keep], pos[keep]
    return {"sens": float(p[c].mean()), "fpr": float(p[~c].mean()), "tp": int((p & c).sum()), "fn": int((~p & c).sum()),
            "fp": int((p & ~c).sum()), "tn": int((~p & ~c).sum())}


def main():
    ds = load()
    S, N = ds.screens, ds.nodules
    assert len(S) == 75119 and len(N) > 30000, (len(S), len(N))
    out = {}
    for net in ("LSS", "ACRIN"):
        sub = ds.subset((S.network == net).to_numpy())
        s, n = sub.screens, sub.nodules
        ev = Evaluator(sub)
        case = s["case"].to_numpy()
        sig = ~s["bac"].to_numpy()
        base_pos = ev.screen_positive(V2022)
        fu = n["k"].to_numpy() > 0
        att = n["att"].to_numpy()
        size = n["mean"].to_numpy()
        new = n["new"].to_numpy() & fu
        grow = n["growing"].to_numpy() & fu
        stable = fu & ~new & ~grow
        row = n["row"].to_numpy()
        r = {"screens": len(s), "nodules": len(n), "cancer_screens": int(case.sum()),
             "fixed_positive_screens": int(s["x4"].sum()), "fixed_positive_cancer": int((s["x4"] & s["case"]).sum()),
             "v2022_all": rates(base_pos, case, np.ones(len(s), bool)), "v2022_sig": rates(base_pos, case, sig)}

        def changed(alt_pos, label):
            d = alt_pos != base_pos
            r[label] = {"screens_changed": int(d.sum()), "cancer_screens_changed": int((d & case).sum()),
                        "all": rates(alt_pos, case, np.ones(len(s), bool)), "sig": rates(alt_pos, case, sig)}

        def screens_with(mask):
            return np.bincount(row[mask], minlength=len(s)) > 0

        # (1) nodules below 4 mm mean diameter: v2022 calls a new part-solid nodule < 6 mm category 3 at any size,
        #     the clause starts at 4 mm, the lower end of the size grid (NLST recorded nodules of 4 mm or more)
        small_ps_new = fu & new & (att == PART) & (size < 4.0)
        r["nodules_mean_below_4mm"] = int((size < 4.0).sum())
        r["new_part_solid_followup_below_4mm"] = int(small_ps_new.sum())
        changed(base_pos | screens_with(small_ps_new), "alt_new_part_solid_any_size")
        # (2) growth: reader flag in the NLST; "cannot assess" (code 9) and suspicious attenuation change are read as
        #     growth. Alternative: only an explicit growth code counts.
        r["growing_followup_nodules"] = int(grow.sum())
        #     Lung-RADS calls a growing solid or part-solid nodule category 4A at any size; the clause starts at 4 mm
        small_grow = grow & np.isin(att, [SOLID, PART]) & (size < 4.0)
        r["growing_solid_ps_below_4mm"] = int(small_grow.sum())
        changed(base_pos | screens_with(small_grow), "alt_growing_any_size")
        changed(base_pos | screens_with(small_grow | small_ps_new), "alt_small_new_or_growing_any_size")
        # (3) stable nodules at an annual follow-up screen are category 2 in the comparator. Alternative: a stable
        #     solid or part-solid nodule of 6 mm or more stays positive.
        st6 = stable & np.isin(att, [SOLID, PART]) & (size >= 6.0)
        r["stable_solid_ps_6mm_followup_nodules"] = int(st6.sum())
        changed(base_pos | screens_with(st6), "alt_stable_6mm_positive")
        # (4) follow-up nodules without a comparison record are read as pre-existing. Alternative: read as new.
        nocomp = fu & ~n["has_comparison"].to_numpy()
        r["followup_nodules_without_comparison"] = int(nocomp.sum())
        alt_new = nocomp & np.isin(att, [SOLID, PART]) & (size >= 4.0) | nocomp & (att == GGO) & (size >= 30.0)
        changed(base_pos | screens_with(alt_new), "alt_no_comparison_as_new")
        # (5) ground-glass nodules: v2022 category 3 needs 30 mm at baseline or when new
        r["ggo_nodules"] = int((att == GGO).sum())
        r["ggo_30mm_or_more"] = int(((att == GGO) & (size >= 30.0)).sum())
        r["part_solid_nodules"] = int((att == PART).sum())
        out[net] = r

    os.makedirs(os.path.join(ROOT, "tables"), exist_ok=True)
    with open(os.path.join(ROOT, "tables", "lungrads_mapping.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
