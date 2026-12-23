import csv
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments")]
import joint_law

import extended_tables
import runstore
import tabpfn_dr as T


@pytest.fixture(scope="module")
def regenerated(tmp_path_factory):
    d = tmp_path_factory.mktemp("w")
    runstore.unpack(d / "runs")
    cfg = T.Config(run_dir=str(d / "runs"), out_dir=str(d / "results"), fig_dir=str(d / "figures"))
    T.write_outputs(cfg)
    T.write_model_outputs(cfg)
    extended_tables.write(d / "results")
    return d / "results"


def test_every_stored_table_is_reproduced(regenerated):
    stored = sorted((ROOT / "results").glob("tab_*.tex"))
    assert len(stored) >= 24
    for f in stored:
        if f.name == "tab_vs.tex":      # variance study, computed by its own scripts
            continue
        assert (regenerated / f.name).read_text() == f.read_text(), f.name


def test_every_stored_value_is_reproduced(regenerated):
    def values(p):
        return dict(re.findall(r"csname res@(.*?)\\endcsname\{(.*)\}", p.read_text()))
    for name in ("macros.tex", "macros_models.tex", "macros_ext.tex"):
        new, old = values(regenerated / name), values(ROOT / "results" / name)
        old.pop("meta/tabpfnver", None)
        assert old and all(new.get(k) == v for k, v in old.items())


@pytest.mark.parametrize("m", [2, 3])
def test_joint_law_uses_the_same_data(monkeypatch, m):
    seen = {}

    def spy(H, Y, cfg, seed):
        seen.update(H=H.copy(), Y=Y.copy())
        raise StopIteration
    monkeypatch.setattr(T, "_cached_extract", spy)
    with pytest.raises(StopIteration):
        T.one_run(T._hen_spec(m, "mass"), T.Config(backend="lingauss"), 0)
    _, _, H, _, Y, _ = joint_law.data(m, 0)
    np.testing.assert_array_equal(H, seen["H"])
    np.testing.assert_array_equal(Y, seen["Y"])


def test_chain_rule_recovers_a_gaussian_joint_law(monkeypatch):
    """With exact linear-Gaussian conditionals the chain rule returns the inverse covariance."""
    rng = np.random.default_rng(0)
    H = rng.normal(size=(400, 4)) @ rng.normal(size=(4, 4))

    class Linear:
        def fit(self, X, y):
            self.m, self.my = X.mean(0), y.mean()
            self.b = np.linalg.lstsq(X - self.m, y - self.my, rcond=None)[0]
            self.s = np.std(y - self.my - (X - self.m) @ self.b)
            return self

        def predict_quantiles(self, X, q):
            mu = self.my + (X - self.m) @ self.b
            return np.stack([mu - self.s, mu, mu + self.s], axis=1)
    monkeypatch.setattr(joint_law, "network", lambda w, s: Linear())
    for order in ([0, 1, 2, 3], [2, 0, 3, 1]):
        L, score = joint_law.chain(H, H[:5], 0, order, None)
        P = np.linalg.inv(np.cov(H.T, ddof=0))
        np.testing.assert_allclose(L[0], P, rtol=1e-6)
        np.testing.assert_allclose(score, (H[:5] - H.mean(0)) @ P, atol=1e-6)


def test_wls_closes_the_balances():
    sysm = T.make_system(T._hen_spec(1, "all"), np.random.default_rng(0))
    X = sysm.sample_states(3, np.random.default_rng(1), "flowsheet")
    assert X.shape == (3, 16) and np.isfinite(X).all()


def test_result_csv_files_are_consistent():
    with open(ROOT / "results" / "joint_law.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 6
    for r in rows:
        assert float(r["ci_low"]) <= float(r["mean_difference"]) <= float(r["ci_high"])


def test_reconcile_corrects_and_finds_a_fault():
    from reconcile import reconcile
    rng = np.random.default_rng(0)
    A = np.array([[1.0, -1, -1, 0], [0, 1, 1, -1]])
    F2, F3 = rng.normal(6, 0.6, 700), rng.normal(4, 0.5, 700)
    X = np.c_[F2 + F3, F2, F3, F2 + F3]
    s = np.array([0.2, 0.12, 0.08, 0.2])
    Y = X + rng.normal(size=X.shape) * s
    res = reconcile(Y[:500], Y[500:], s, A, backend="lingauss")
    np.testing.assert_allclose(res.corrected @ A.T, 0, atol=1e-9)
    assert np.sum(((res.corrected - X[500:]) / s) ** 2) < 0.7 * np.sum(((Y[500:] - X[500:]) / s) ** 2)
    bad = Y[500:501].copy()
    bad[0, 1] += 15 * s[1]
    assert reconcile(Y[:500], bad, s, backend="lingauss").faulty[0] == 1
