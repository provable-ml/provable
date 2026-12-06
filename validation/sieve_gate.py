import warnings
from multiprocessing import Pool
import numpy as np
import pandas as pd
from tabulate import tabulate
from provable.sieve import CertifiedDiscovery
from provable.certificates.records import eval_atom_spec


class SieveGateValidation:
    """Simulations behind two statements about the sieve's gate: the support of every atom is fixed without the S2 outcomes, and the selective intervals of the claims table hold the false coverage rate of the certified set at q.

    A  The level of the gate under the three harvest settings. Worlds of pure noise: every certified atom is false, so the share of worlds with a certified atom is the gate's realised error and BH promises at most q. Arms: the default (harvest from a second engine fitted on S1 only), harvest_rows='train' (harvest from the engine, which is fitted on S1 + S2: the harvest of 0.12.1 and earlier), and n_harvest=0. A harvested member of the core is a harvested cut or a conjunction with a harvested part. Under the null its squared t statistic on S2 has mean 1 when its threshold did not read the S2 outcomes.
       Expected: the default and the no-harvest arm hold q, within two standard errors. The mean squared t of the harvested members of the core is 1 in the default arm (0.90 to 1.10) and above 1 under 'train' (at least 1.08).
    B  What the default costs. Worlds with planted effects, same three arms: number certified and test error of the certified core.
       Expected: the default certifies within 20% of the count under 'train', with a test error of the certified core within 1%.
    C  The false coverage rate of the two interval pairs of the claims table, in the default arm, on the planted worlds and on worlds of twelve weak effects near the bar. The partial effect a claim's interval is meant to cover is the coefficient of its atom in the population regression of the outcome on the run's own tested family, computed here by regressing the noise-free mean on that family over a large fresh sample. A world's false coverage proportion is the share of its certified atoms whose interval misses, zero when nothing is certified.
       Expected: the selective pair holds the false coverage rate at q, within two standard errors, in both kinds of world. On the weak-effect worlds the marginal 95% pair misses more than 5% of the certified atoms.

    All worlds have 4,000 rows and 20 standard normal features, unit noise, q = 0.10, and run at the defaults otherwise. One xgboost thread per fit, so the record does not move with the number of cores.
    """

    N, K, Q, FRESH = 4000, 20, 0.10, 100_000
    ARMS = {"default (S1 harvest)": {}, "harvest_rows='train'": {"harvest_rows": "train"}, "n_harvest=0": {"n_harvest": 0}}

    @staticmethod
    def mean(kind: str, X: pd.DataFrame) -> np.ndarray: return np.zeros(len(X)) if kind == "noise" else (0.5 * (X["x0"] > 0.3) + 0.6 * ((X["x1"] > -0.5) & (X["x2"] > 0.2)) + 0.3 * X["x3"]).to_numpy(float) if kind == "planted" else 0.14 * (X[[f"x{j}" for j in range(12)]] > 0).sum(axis=1).to_numpy(float)

    @staticmethod
    def frame(rng: np.random.Generator, n: int) -> pd.DataFrame: return pd.DataFrame(rng.normal(size=(n, SieveGateValidation.K)), columns=[f"x{j}" for j in range(SieveGateValidation.K)])

    @staticmethod
    def involved(cd: CertifiedDiscovery, j: int) -> bool: return cd.atom_src_[j] == "harvest" or (cd.atom_spec_[j]["kind"] == "conj" and any(p.get("src") == "harvest" for p in cd.atom_spec_[j]["parts"]))

    @staticmethod
    def truth(cd: CertifiedDiscovery, kind: str, seed: int) -> np.ndarray:
        Xf = SieveGateValidation.frame(np.random.default_rng(10_000_000 + seed), SieveGateValidation.FRESH)
        D = np.column_stack([np.ones(len(Xf))] + [eval_atom_spec(cd.atom_spec_[j], Xf) for j in cd.core_])
        return np.linalg.lstsq(D, SieveGateValidation.mean(kind, Xf), rcond=None)[0][1:]

    @staticmethod
    def cell(args: tuple) -> dict:
        kind, seed, arm, cover = args
        rng = np.random.default_rng(seed); X = SieveGateValidation.frame(rng, SieveGateValidation.N); y = SieveGateValidation.mean(kind, X) + rng.normal(size=SieveGateValidation.N)
        cd = CertifiedDiscovery(fdr_q=SieveGateValidation.Q, seed=0, verbose=False, xgb_params=dict(n_jobs=1), **SieveGateValidation.ARMS[arm]); cd.run(X, y)
        inv = np.array([SieveGateValidation.involved(cd, j) for j in cd.core_], bool); t2 = np.asarray(cd.core_t_, float) ** 2
        out = dict(kind=kind, seed=seed, arm=arm, khat=int(cd.khat_), core=len(cd.core_), n_inv=int(inv.sum()), t2_inv=float(t2[inv].sum()), n_oth=int((~inv).sum()), t2_oth=float(t2[~inv].sum()), cert_inv=int(sum(SieveGateValidation.involved(cd, j) for j in cd.certified_)), mse=float(cd.perf_["certified core [train-fit] *"]["test_mse"]), miss_marg=0, miss_sel=0)
        if cover and cd.khat_:
            b = dict(zip(cd.core_, SieveGateValidation.truth(cd, kind, seed))); c = cd.claims_; tv = np.array([b[int(j)] for j in c["atom_id"]])
            out.update(miss_marg=int(((tv < c["ci_lo"]) | (tv > c["ci_hi"])).sum()), miss_sel=int(((tv < c["ci_lo_sel"]) | (tv > c["ci_hi_sel"])).sum()))
        return out

    def __init__(self, procs: int): self.procs, self.checks = procs, []

    def cells(self, kind: str, seeds: range, arms: list, cover: bool) -> pd.DataFrame:
        with Pool(self.procs) as pool: return pd.DataFrame(pool.map(self.cell, [(kind, s, a, cover) for s in seeds for a in arms], chunksize=4))

    def check(self, label: str, expected: str, observed: float, holds: bool) -> None: self.checks.append([label, expected, f"{observed:.3f}", "holds" if holds else "MISSES"])

    def level(self, seeds: range) -> None:
        d = self.cells("noise", seeds, list(self.ARMS), False); rows = []
        for arm in self.ARMS:
            g = d[d.arm == arm]; p = float((g.khat >= 1).mean()); se = float(np.sqrt(p * (1 - p) / len(g))); t2i = float(g.t2_inv.sum() / max(g.n_inv.sum(), 1))
            rows.append([arm, len(g), p, se, float(g.khat.mean()), float(g.core.mean()), int(g.n_inv.sum()), t2i if g.n_inv.sum() else float("nan"), float(g.t2_oth.sum() / g.n_oth.sum()), int(g.khat.sum()), int(g.cert_inv.sum())])
            if arm != "harvest_rows='train'": self.check(f"A  {arm}: share of noise worlds with a certified atom", f"at most q + 2 se = {self.Q + 2 * np.sqrt(self.Q * (1 - self.Q) / len(g)):.3f}", p, p <= self.Q + 2 * np.sqrt(self.Q * (1 - self.Q) / len(g)))
            if arm == "default (S1 harvest)": self.check("A  default: mean squared t on S2, harvested members of the core", "0.90 to 1.10", t2i, 0.90 <= t2i <= 1.10)
            if arm == "harvest_rows='train'": self.check("A  'train': mean squared t on S2, harvested members of the core", "at least 1.08", t2i, t2i >= 1.08)
        print(f"A   level of the gate on pure noise: {len(seeds)} worlds per arm, seeds {seeds[0]}..{seeds[-1]}, q {self.Q}. Every certified atom is false.")
        print(tabulate(rows, headers=["arm", "worlds", "share with a certified atom", "se", "mean certified", "mean core", "harvested in core", "their mean t^2 on S2", "mean t^2, other members", "certified atoms", "of which harvested"], tablefmt="psql", floatfmt=".3f"))

    def cost_and_coverage(self, seeds_planted: range, seeds_weak: range) -> None:
        d = pd.concat([self.cells("planted", seeds_planted, [a], a == "default (S1 harvest)") for a in self.ARMS], ignore_index=True); rows = []
        for arm in self.ARMS:
            g = d[d.arm == arm]; rows.append([arm, len(g), float((g.khat >= 1).mean()), float(g.khat.mean()), float(g.core.mean()), float(g.mse.mean()), float(g.t2_inv.sum() / max(g.n_inv.sum(), 1)) if g.n_inv.sum() else float("nan")])
        base, dflt = d[d.arm == "harvest_rows='train'"], d[d.arm == "default (S1 harvest)"]
        self.check("B  default against 'train': ratio of mean certified", "0.80 to 1.20", float(dflt.khat.mean() / base.khat.mean()), 0.80 <= dflt.khat.mean() / base.khat.mean() <= 1.20)
        self.check("B  default against 'train': ratio of certified-core test MSE", "0.99 to 1.01", float(dflt.mse.mean() / base.mse.mean()), 0.99 <= dflt.mse.mean() / base.mse.mean() <= 1.01)
        print(f"\nB   planted effects (0.5 on x0 > 0.3, 0.6 on x1 > -0.5 and x2 > 0.2, 0.3 x3): {len(seeds_planted)} worlds per arm, seeds {seeds_planted[0]}..{seeds_planted[-1]}")
        print(tabulate(rows, headers=["arm", "worlds", "share with a certified atom", "mean certified", "mean core", "certified-core test MSE", "mean t^2 on S2, harvested members"], tablefmt="psql", floatfmt=".4f"))
        w = self.cells("weak", seeds_weak, ["default (S1 harvest)"], True); rows = []
        for name, g in (("planted", dflt), ("twelve weak effects (0.14 on x_j > 0)", w)):
            k = np.maximum(g.khat.to_numpy(), 1); fm, fs = g.miss_marg.to_numpy() / k, g.miss_sel.to_numpy() / k; n = max(int(g.khat.sum()), 1)
            rows.append([name, len(g), float(g.khat.mean()), float(fm.mean()), float(fs.mean()), float(fs.std(ddof=1) / np.sqrt(len(g))), float(g.miss_marg.sum() / n), float(g.miss_sel.sum() / n)])
            self.check(f"C  {name}: false coverage rate of the selective pair", f"at most q + 2 se = {self.Q + 2 * fs.std(ddof=1) / np.sqrt(len(g)):.3f}", float(fs.mean()), fs.mean() <= self.Q + 2 * fs.std(ddof=1) / np.sqrt(len(g)))
        self.check("C  weak effects: share of certified atoms the marginal 95% pair misses", "above 0.05", rows[1][6], rows[1][6] > 0.05)
        print(f"\nC   false coverage of the claims' intervals, default arm. Truth: the coefficient of the atom in the regression of the noise-free mean on the run's tested family over {self.FRESH:,} fresh rows. Weak-effect worlds: seeds {seeds_weak[0]}..{seeds_weak[-1]}.")
        print(tabulate(rows, headers=["worlds", "n", "mean certified", "FCR, marginal 95% pair", "FCR, selective pair", "se", "certified atoms missed, marginal", "certified atoms missed, selective"], tablefmt="psql", floatfmt=".4f"))

    def run(self) -> None:
        self.level(range(1000, 1600))
        self.cost_and_coverage(range(1600, 1750), range(2000, 2200))
        print("\nexpected against observed")
        print(tabulate(self.checks, headers=["quantity", "expected", "observed", ""], tablefmt="psql", disable_numparse=True))


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    PROCS = 2
    v = SieveGateValidation(PROCS)
    v.run()
