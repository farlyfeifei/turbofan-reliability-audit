"""Round-14 PUBLIC-ONLY design calculation, vectorised implementation (new file; same candidates, test, planning model
and selection rule as strat_pps_design_public_round14.py, which is too slow for the full grid). Reads only public/ files.
Writes strat_pps_design_fast_public_round14.json (new file)."""
import itertools, json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import strat_pps_design_public_round14 as D

N = D.N


def subset_probs_dp(weights, n):
    M = len(weights)
    w = np.asarray(weights, float)
    dp = {0: 1.0}
    for _ in range(n):
        nd = {}
        for mask, p in dp.items():
            rem = sum(w[i] for i in range(M) if not (mask >> i) & 1)
            k = M - bin(mask).count("1")
            for i in range(M):
                if (mask >> i) & 1:
                    continue
                q = w[i] / rem if rem > 0 else 1.0 / k
                m2 = mask | (1 << i)
                nd[m2] = nd.get(m2, 0.0) + p * q
        dp = nd
    return dp


def masks_to_idx(mask, M):
    return tuple(i for i in range(M) if (mask >> i) & 1)


class Block:
    """All samples for a fixed (dataset, n_A); precomputes sample x H0 failure counts and planning weights."""
    def __init__(self, ds, nA):
        self.ds, self.nA = ds, nA
        fr, A, B = D.strata_after_anchor(ds)
        self.fr, self.A, self.B = fr, A, B
        idx = {u: i for i, u in enumerate(fr)}
        M = len(fr)
        nB = N - nA
        self.subsA = [tuple(c) for c in itertools.combinations(range(len(A)), nA)]
        self.subsB = [tuple(c) for c in itertools.combinations(range(len(B)), nB)]
        samples = []
        for ia, ka in enumerate(self.subsA):
            for ib, kb in enumerate(self.subsB):
                units = tuple(sorted([A[i] for i in ka] + [B[i] for i in kb]))
                samples.append((ia, ib, units))
        self.samples = samples
        S = np.zeros((len(samples), M))
        for r, (_, _, units) in enumerate(samples):
            for u in units: S[r, idx[u]] = 1.0
        h0 = [s for k in range(0, D.CAP[ds] + 1) for s in itertools.combinations(range(M), k)]
        H = np.zeros((M, len(h0)))
        for j, s in enumerate(h0):
            for i in s: H[i, j] = 1.0
        F = np.rint(S @ H).astype(np.int8)
        self.F = F  # int8 sample x H0 failure counts; indicators computed per f to save memory
        # planning: for each sample, enumerate outcomes
        rows_w, rows_ok_base, rows_f, rows_s = [], [], [], []
        self.plan = []
        for r, (_, _, units) in enumerate(samples):
            rest = [u for u in fr if u not in units]
            drest = D.pb([D.pf[(ds, u)] for u in rest])
            for ys in itertools.product((0, 1), repeat=len(units)):
                wt = 1.0
                for u, y in zip(units, ys):
                    wt *= D.pf[(ds, u)] if y == 1 else 1 - D.pf[(ds, u)]
                f = sum(ys)
                pt = D.tail_ge_pb(drest, D.CAP[ds] - f + 1)
                self.plan.append((r, f, wt, pt, f > D.CAP[ds]))
        self.plan_s = np.array([x[0] for x in self.plan])
        self.plan_f = np.array([x[1] for x in self.plan])
        self.plan_w = np.array([x[2] for x in self.plan])
        self.plan_pt = np.array([x[3] for x in self.plan])
        self.plan_cons = np.array([x[4] for x in self.plan])

    def evaluate_many(self, plist):
        """plist: list of design prob vectors aligned with self.samples."""
        P = np.array(plist)  # C x S
        C = P.shape[0]
        maxp = np.zeros((C, N + 1))
        CH = 1500  # candidate chunks keep the C x H0 matrix small (memory)
        for f in range(N + 1):
            ind = (self.F >= f).astype(float)
            for a in range(0, C, CH):
                maxp[a:a + CH, f] = (P[a:a + CH] @ ind).max(axis=1)
            del ind
        rej = maxp <= D.ALPHA + 1e-12  # C x (N+1)
        pc = np.zeros(C)
        wpt = self.plan_w * self.plan_pt
        for a in range(0, C, CH):
            Ps = P[a:a + CH][:, self.plan_s]  # chunk x L
            contrib = Ps * wpt[None, :]
            ok = rej[a:a + CH][:, self.plan_f] | self.plan_cons[None, :]
            pc[a:a + CH] = (contrib * ok).sum(axis=1)
        return pc, rej, maxp

    def probs_strat(self, cA, gA, cB, gB):
        A, B = self.A, self.B
        ds = self.ds
        pa = subset_probs_dp([D.size_w(D.pf[(ds, u)], cA, gA) for u in A], self.nA)
        pb = subset_probs_dp([D.size_w(D.pf[(ds, u)], cB, gB) for u in B], N - self.nA)
        dA = {tuple(masks_to_idx(m, len(A))): p for m, p in pa.items()}
        dB = {tuple(masks_to_idx(m, len(B))): p for m, p in pb.items()}
        va = np.array([dA[k] for k in self.subsA])
        vb = np.array([dB[k] for k in self.subsB])
        return np.array([va[ia] * vb[ib] for ia, ib, _ in self.samples])


if __name__ == "__main__":
    t0 = time.time()
    res = {"note": __doc__, "strata": {}, "reference_unstratified": {}, "candidates": {}}
    for ds in ["FD002", "FD004"]:
        fr, A, B = D.strata_after_anchor(ds)
        res["strata"][ds] = {"frame": fr, "A": A, "B": B}
    # reference check against the slow implementation
    for ds in ["FD002", "FD004"]:
        for nm, (c, g) in [("Q4", D.Q4[ds]), ("Q5", D.Q5[ds])]:
            r = D.evaluate_design(ds, D.unstrat_samples(ds, c, g))
            res["reference_unstratified"][f"{ds}|{nm}"] = r
    check = []
    sel = {}
    for ds in ["FD002", "FD004"]:
        rows = []
        for nA in [0, 1, 2, 3]:
            tb = time.time()
            blk = Block(ds, nA)
            gAs = D.GS if nA > 0 else [0.0]
            cAs = D.CS if nA > 0 else [1.0]
            params, plist = [], []
            for cA in cAs:
                for gA in gAs:
                    for cB in D.CS:
                        for gB in D.GS:
                            params.append((cA, gA, cB, gB))
                            plist.append(blk.probs_strat(cA, gA, cB, gB))
            pc, rej, maxp = blk.evaluate_many(plist)
            for i, (cA, gA, cB, gB) in enumerate(params):
                rows.append({"n_A": nA, "n_B": N - nA, "A": {"c": cA, "gamma": gA}, "B": {"c": cB, "gamma": gB},
                             "plan_P_correct": float(pc[i]), "rejection_region_f": [f for f in range(N + 1) if rej[i, f]],
                             "max_p_by_f": {str(f): float(maxp[i, f]) for f in range(N + 1)},
                             "prob_sum": float(plist[i].sum())})
            # spot check vs slow implementation: 5 spread-out candidates of this block
            for j in np.linspace(0, len(params) - 1, 5).astype(int):
                cA, gA, cB, gB = params[j]
                slow = D.evaluate_design(ds, D.strat_samples(ds, nA, cA, gA, cB, gB))
                fast = rows[-len(params) + j]
                check.append({"ds": ds, "n_A": nA, "params": [cA, gA, cB, gB], "slow": slow["plan_P_correct"], "fast": fast["plan_P_correct"],
                              "abs_diff": abs(slow["plan_P_correct"] - fast["plan_P_correct"]),
                              "region_same": slow["rejection_region_f"] == fast["rejection_region_f"]})
            print(ds, "nA", nA, "candidates", len(params), "block %.0fs" % (time.time() - tb), "total %.0fs" % (time.time() - t0), flush=True)
        res["candidates"][ds] = rows
        best = max(rows, key=lambda r: (round(r["plan_P_correct"], 12), -r["n_A"], r["B"]["c"], -r["B"]["gamma"], r["A"]["c"], -r["A"]["gamma"]))
        sel[ds] = best
        sel[ds + "_top10"] = sorted(rows, key=lambda r: -r["plan_P_correct"])[:10]
        sel[ds + "_best_by_nA"] = {str(nA): max([r for r in rows if r["n_A"] == nA], key=lambda r: r["plan_P_correct"]) for nA in [0, 1, 2, 3]}
        print(ds, "selected", json.dumps({k: best[k] for k in ["n_A", "n_B", "A", "B", "plan_P_correct", "rejection_region_f"]}), flush=True)
    res["selected"] = sel
    res["check_fast_vs_slow"] = check
    res["plan_joint_selected"] = sel["FD002"]["plan_P_correct"] * sel["FD004"]["plan_P_correct"]
    out = Path(__file__).with_suffix(".json")
    assert not out.exists()
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print("joint", res["plan_joint_selected"], "checks max diff", max(c["abs_diff"] for c in check), "regions same", all(c["region_same"] for c in check), "%.0fs" % (time.time() - t0))
