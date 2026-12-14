import warnings
from multiprocessing import Pool
import numpy as np
import pandas as pd
from tabulate import tabulate
from provable.sieve import CertifiedDiscovery
from provable.certificates.records import eval_atom_spec


class ConjShadowValidation:
    """Simulations behind three statements about `conj_shadow`, the keyword that decides which conjunctions the sieve builds, at its default 0.5 and at 0.9, the default of 0.14.0 and earlier.

    A conjunction of two atoms is built only when its share of the S1 rows is under `conj_shadow` times the share of its smaller part. At 0.5 no conjunction covers half or more of either of its parts. For two atoms on independent columns, 0.9 builds the pair unless one of the two holds on nine tenths of the rows or more, and 0.5 builds it only when both hold on fewer than half of the rows.

    A  What 0.5 gains. One planted atom of moderate strength, about 4 standard errors on the S2 rows.
       A1: y = 0.17 [c0 = 1] + noise.
       A2: y = 0.16 [x0 >= 0.5] + noise. The cell holds 0.31 of the rows and its cut lies between two of the dictionary's quantile cuts, 0.43 and 0.76.
       Recovered: a certified atom that is a single cut, not a conjunction, on the planted cell. On A1 that is the cell c0 = 1. On A2 it is a cut of x0 between 0.30 and 0.69, a cell that correlates at least 0.85 with the planted one.
       Column named: any certified atom that uses the planted column, alone or as a part of a conjunction. It is printed beside "recovered".
       Expected: on each world the planted atom is recovered in more worlds at 0.5 than at 0.9, and the difference is more than two paired standard errors. On A1 the difference is at least 0.25 of the worlds.
    B  What 0.5 costs. A planted conjunction that covers more than half of one of its parts: y = e [c0 = 1 and c1 = 1] + noise. The conjunction holds on 0.15 of the rows and covers 0.6 of the cell c0 = 1, so 0.9 can build it and 0.5 cannot.
       B1: e = 0.50, about 10 standard errors on the S2 rows.
       B2: e = 0.28, about 5.5.
       Named: the conjunction of the two planted cells is certified.
       Found: it is named, or one of its two parts is certified in a run whose tested family does not hold it. A part certified beside the tested conjunction is not counted, because it has no effect outside the conjunction.
       Expected: at 0.5 the planted conjunction is in the dictionary of no run. At 0.9 it is named in at least half of the worlds of B1. At 0.5 the part c0 = 1 is certified in at least 0.85 of the worlds of B1. On B1 and on B2 the share found at 0.5 is at least the share found at 0.9 minus 0.05.
    C  The error rate. Worlds of pure noise, where every certified atom is false, and the four planted worlds. The off-column share of a world is the number of its certified atoms that use no planted column over the number of its certified atoms, zero when nothing is certified.
       Expected: on pure noise the share of worlds with a certified atom is not higher at 0.5 than at 0.9 by more than two paired standard errors. On each planted world, at each value, the mean off-column share is at most q, within two standard errors.

    All worlds have 8,000 rows and 20 independent columns: x0 to x17 standard normal, c0 and c1 with values 0 and 1, P(c0 = 1) = 0.25 and P(c1 = 1) = 0.6. Unit normal noise, q = 0.10. 200 worlds for each planted world and 600 of pure noise: seeds 2000..2199 (A1), 2200..2399 (A2), 2400..2599 (B1), 2600..2799 (B2), 3000..3599 (noise). The two values run on the same rows with the same seed, at the defaults otherwise. A paired standard error is the standard deviation of the per-world differences over the square root of the number of worlds. One xgboost thread per fit, so the record does not move with the number of cores.
    """

    N, Q = 8000, 0.10
    ARMS = {"0.5 (the default)": {}, "0.9": {"conj_shadow": 0.9}}
    NEW, OLD = "0.5 (the default)", "0.9"
    WORLDS = {"A1": ("0.17 on c0 = 1", ("c0",), range(2000, 2200)), "A2": ("0.16 on x0 >= 0.5", ("x0",), range(2200, 2400)), "B1": ("0.50 on c0 = 1 and c1 = 1", ("c0", "c1"), range(2400, 2600)), "B2": ("0.28 on c0 = 1 and c1 = 1", ("c0", "c1"), range(2600, 2800)), "noise": ("nothing planted", (), range(3000, 3600))}

    @staticmethod
    def frame(rng: np.random.Generator, n: int) -> pd.DataFrame: return pd.DataFrame({**{f"x{j}": rng.normal(size=n) for j in range(18)}, "c0": (rng.random(n) < 0.25).astype(float), "c1": (rng.random(n) < 0.6).astype(float)})

    @staticmethod
    def cell_of(kind: str, X: pd.DataFrame) -> np.ndarray: return (X["c0"] == 1).to_numpy(float) if kind == "A1" else (X["x0"] >= 0.5).to_numpy(float) if kind == "A2" else ((X["c0"] == 1) & (X["c1"] == 1)).to_numpy(float) if kind in ("B1", "B2") else np.zeros(len(X))

    @staticmethod
    def mean(kind: str, X: pd.DataFrame) -> np.ndarray: return {"A1": 0.17, "A2": 0.16, "B1": 0.50, "B2": 0.28, "noise": 0.0}[kind] * ConjShadowValidation.cell_of(kind, X)

    @staticmethod
    def columns(spec: dict) -> set: return set().union(*(ConjShadowValidation.columns(p) for p in spec["parts"])) if spec["kind"] == "conj" else {c for c, _, _ in spec["conds"]} if spec["kind"] == "path" else {spec["col"]}

    @staticmethod
    def cut_on(spec: dict, col: str, lo: float = -np.inf, hi: float = np.inf) -> bool: return spec["kind"] == "ge" and spec["col"] == col and lo <= spec["thr"] <= hi

    @staticmethod
    def planted_conj(spec: dict) -> bool: return spec["kind"] == "conj" and all(p["kind"] == "ge" for p in spec["parts"]) and {p["col"] for p in spec["parts"]} == {"c0", "c1"}

    @staticmethod
    def t_alone(a: np.ndarray, y: np.ndarray) -> float:
        if a.std() == 0: return float("nan")
        ac, yc = a - a.mean(), y - y.mean(); b = float(ac @ yc / (ac @ ac)); r = yc - b * ac
        return b / float(np.sqrt(r @ r / (len(y) - 2) / (ac @ ac)))

    @staticmethod
    def largest_cover(cd: CertifiedDiscovery) -> float:
        X1 = cd.X_.iloc[cd.idx_s1]; out = 0.0
        for s in cd.atom_spec_:
            if s["kind"] != "conj": continue
            a, b = (eval_atom_spec(p, X1) for p in s["parts"]); out = max(out, float((a * b).mean() / min(a.mean(), b.mean())))
        return out

    @staticmethod
    def cell(args: tuple) -> dict:
        kind, seed, arm = args; V = ConjShadowValidation
        rng = np.random.default_rng(seed); X = V.frame(rng, V.N); y = V.mean(kind, X) + rng.normal(size=V.N)
        cd = CertifiedDiscovery(fdr_q=V.Q, seed=0, verbose=False, xgb_params=dict(n_jobs=1), **V.ARMS[arm]); cd.run(X, y)
        own = set(V.WORLDS[kind][1]); cert = [cd.atom_spec_[j] for j in cd.certified_]; core = [cd.atom_spec_[j] for j in cd.core_]
        n_off = sum(1 for s in cert if not (V.columns(s) & own)) if own else 0
        named = any(V.planted_conj(s) for s in cert); tested = any(V.planted_conj(s) for s in core); part0, part1 = any(V.cut_on(s, "c0") for s in cert), any(V.cut_on(s, "c1") for s in cert)
        return dict(kind=kind, seed=seed, arm=arm, khat=int(cd.khat_), P=int(cd.P_), n_conj=int(cd.dict_counts_["conj"]), cover=V.largest_cover(cd), t_alone=V.t_alone(V.cell_of(kind, X.iloc[cd.idx_s2]), y[cd.idx_s2]), recovered=int(any(V.cut_on(s, "c0") for s in cert) if kind == "A1" else any(V.cut_on(s, "x0", 0.30, 0.69) for s in cert) if kind == "A2" else 0), col_named=int(any(V.columns(s) & own for s in cert)), in_dict=int(any(V.planted_conj(s) for s in cd.atom_spec_)), tested=int(tested), named=int(named), part0=int(part0), part1=int(part1), found=int(named or (not tested and (part0 or part1))), n_off=n_off, off=n_off / cd.khat_ if cd.khat_ else 0.0)

    def __init__(self, procs: int): self.procs, self.checks = procs, []

    def cells(self, kind: str, seeds: range) -> pd.DataFrame:
        with Pool(self.procs) as pool: return pd.DataFrame(pool.map(self.cell, [(kind, s, a) for s in seeds for a in self.ARMS], chunksize=4))

    def check(self, label: str, expected: str, observed: float, holds: bool) -> None: self.checks.append([label, expected, str(observed) if isinstance(observed, int) else f"{observed:.3f}", "holds" if holds else "MISSES"])

    def paired(self, d: pd.DataFrame, col: str) -> tuple:
        w = d.pivot(index="seed", columns="arm", values=col); diff = (w[self.NEW] - w[self.OLD]).to_numpy(float)
        return float(w[self.NEW].mean()), float(w[self.OLD].mean()), float(diff.mean()), float(diff.std(ddof=1) / np.sqrt(len(diff)))

    def gain(self, data: dict) -> None:
        rows, pairs = [], []
        for k in ("A1", "A2"):
            d = data[k]
            for arm in self.ARMS:
                g = d[d.arm == arm]; rows.append([k, arm, len(g), float(g.recovered.mean()), float(g.col_named.mean()), float(g.khat.mean()), float(g.t_alone.mean()), float(g.P.median()), float(g.n_conj.mean()), float(g.cover.max())])
            new, old, diff, se = self.paired(d, "recovered"); pairs.append([k, new, old, diff, se, diff / se if se else float("nan")])
            self.check(f"A  {k}: recovered at 0.5 minus recovered at 0.9", f"more than 2 paired se = {2 * se:.3f}", diff, diff > 2 * se)
            if k == "A1": self.check("A  A1: recovered at 0.5 minus recovered at 0.9", "at least 0.25", diff, diff >= 0.25)
        print(f"A   one planted atom: A1 {self.WORLDS['A1'][0]}, seeds {self.WORLDS['A1'][2][0]}..{self.WORLDS['A1'][2][-1]}. A2 {self.WORLDS['A2'][0]}, seeds {self.WORLDS['A2'][2][0]}..{self.WORLDS['A2'][2][-1]}. Recovered: a certified single cut on the planted cell (A2: a cut of x0 between 0.30 and 0.69).")
        print(tabulate(rows, headers=["world", "conj_shadow", "worlds", "recovered", "column named", "mean certified", "mean t of the planted cell alone on S2", "dictionary size (median)", "conjunctions in it (mean)", "largest share of a part one covers on S1"], tablefmt="psql", floatfmt=".3f"))
        print(tabulate(pairs, headers=["world", "recovered at 0.5", "at 0.9", "difference", "paired se", "difference in paired se"], tablefmt="psql", floatfmt=".3f"))

    def cost(self, data: dict) -> None:
        rows = []
        for k in ("B1", "B2"):
            d = data[k]
            for arm in self.ARMS:
                g = d[d.arm == arm]; rows.append([k, arm, len(g), int(g.in_dict.sum()), float(g.tested.mean()), float(g.named.mean()), float(g.part0.mean()), float(g.part1.mean()), float(g.found.mean()), float(g.khat.mean()), float(g.t_alone.mean())])
        n_in = int(sum(data[k][data[k].arm == self.NEW].in_dict.sum() for k in ("B1", "B2"))); b1 = data["B1"]
        self.check("B  runs at 0.5 with the planted conjunction in the dictionary, B1 and B2", "0", n_in, n_in == 0)
        self.check("B  B1: named at 0.9", "at least 0.50", float(b1[b1.arm == self.OLD].named.mean()), b1[b1.arm == self.OLD].named.mean() >= 0.50)
        self.check("B  B1: the part c0 = 1 certified at 0.5", "at least 0.85", float(b1[b1.arm == self.NEW].part0.mean()), b1[b1.arm == self.NEW].part0.mean() >= 0.85)
        for k in ("B1", "B2"):
            new, old, _, _ = self.paired(data[k], "found"); self.check(f"B  {k}: found at 0.5", f"at least found at 0.9 - 0.05 = {old - 0.05:.3f}", new, new >= old - 0.05)
        print(f"\nB   a planted conjunction that covers 0.6 of one of its parts: B1 {self.WORLDS['B1'][0]}, seeds {self.WORLDS['B1'][2][0]}..{self.WORLDS['B1'][2][-1]}. B2 {self.WORLDS['B2'][0]}, seeds {self.WORLDS['B2'][2][0]}..{self.WORLDS['B2'][2][-1]}. Found: named, or a part certified in a run whose tested family does not hold the conjunction.")
        print(tabulate(rows, headers=["world", "conj_shadow", "worlds", "runs with it in the dictionary", "tested", "named", "part c0 = 1 certified", "part c1 = 1 certified", "found", "mean certified", "mean t of the planted cell alone on S2"], tablefmt="psql", floatfmt=".3f"))

    def level(self, data: dict) -> None:
        d = data["noise"]; d = d.assign(any_cert=(d.khat >= 1).astype(int)); rows = []
        for arm in self.ARMS:
            g = d[d.arm == arm]; p = float(g.any_cert.mean()); rows.append([arm, len(g), p, float(np.sqrt(p * (1 - p) / len(g))), self.Q, float(g.khat.mean()), float(g.P.median()), float(g.n_conj.mean())])
        new, old, diff, se = self.paired(d, "any_cert")
        self.check("C  noise: share with a certified atom at 0.5 minus the share at 0.9", f"at most 2 paired se = {2 * se:.3f}", diff, diff <= 2 * se)
        print(f"\nC   the error rate. Pure noise: {d.seed.nunique()} worlds, seeds {self.WORLDS['noise'][2][0]}..{self.WORLDS['noise'][2][-1]}, every certified atom is false. Share at 0.5 minus share at 0.9: {diff:.3f}, paired se {se:.3f}.")
        print(tabulate(rows, headers=["conj_shadow", "worlds", "share with a certified atom", "se", "q", "mean certified", "dictionary size (median)", "conjunctions in it (mean)"], tablefmt="psql", floatfmt=".3f"))
        rows = []
        for k in ("A1", "A2", "B1", "B2"):
            for arm in self.ARMS:
                g = data[k][data[k].arm == arm]; m, se = float(g.off.mean()), float(g.off.std(ddof=1) / np.sqrt(len(g))); rows.append([k, arm, len(g), m, se, self.Q + 2 * se, int(g.khat.sum()), int(g.n_off.sum())])
                self.check(f"C  {k} at {arm.split()[0]}: mean off-column share", f"at most q + 2 se = {self.Q + 2 * se:.3f}", m, m <= self.Q + 2 * se)
        print("    The planted worlds. Off-column share of a world: its certified atoms that use no planted column over its certified atoms, zero when nothing is certified.")
        print(tabulate(rows, headers=["world", "conj_shadow", "worlds", "mean off-column share", "se", "q + 2 se", "certified atoms", "of which off-column"], tablefmt="psql", floatfmt=".3f"))

    def run(self) -> None:
        if CertifiedDiscovery().conj_shadow != 0.5: raise SystemExit("this record is for a package whose default conj_shadow is 0.5")
        data = {k: self.cells(k, seeds) for k, (_, _, seeds) in self.WORLDS.items()}
        self.gain(data); self.cost(data); self.level(data)
        print("\nexpected against observed")
        print(tabulate(self.checks, headers=["quantity", "expected", "observed", ""], tablefmt="psql", disable_numparse=True))


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    PROCS = 2
    v = ConjShadowValidation(PROCS)
    v.run()
