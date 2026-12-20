"""Contextual bandits for choosing the ask amount, plus off-policy evaluation."""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures

from .simulator import AMOUNTS

K = len(AMOUNTS)
SCALE = float(AMOUNTS.max())  # rewards are divided by this inside the models


class _LinearArms:
    """One ridge regression per arm, updated online."""

    def __init__(self, d, lam=1.0):
        self.d = d
        self.A = np.stack([lam * np.eye(d) for _ in range(K)])
        self.b = np.zeros((K, d))

    def theta(self):
        return np.stack([np.linalg.solve(self.A[k], self.b[k]) for k in range(K)])

    def update(self, x, a, r):
        self.A[a] += np.outer(x, x)
        self.b[a] += (r / SCALE) * x


class LinUCB(_LinearArms):
    name = "LinUCB"

    def __init__(self, d, alpha=0.5, **kw):
        super().__init__(d, **kw)
        self.alpha = alpha

    def choose(self, x, rng=None):
        th = self.theta()
        scores = [th[k] @ x + self.alpha * np.sqrt(x @ np.linalg.solve(self.A[k], x)) for k in range(K)]
        return int(np.argmax(scores))


class LinTS(_LinearArms):
    name = "LinTS"

    def __init__(self, d, v=0.3, **kw):
        super().__init__(d, **kw)
        self.v = v

    def choose(self, x, rng):
        th = self.theta()
        scores = []
        for k in range(K):
            cov = self.v ** 2 * np.linalg.inv(self.A[k])
            sample = rng.multivariate_normal(th[k], cov)
            scores.append(sample @ x)
        return int(np.argmax(scores))

    def propensities(self, x, rng, n=200):
        """Monte-Carlo estimate of P(action) -- log this for off-policy eval."""
        counts = np.zeros(K)
        for _ in range(n):
            counts[self.choose(x, rng)] += 1
        return np.clip(counts / n, 1e-3, 1.0) / np.clip(counts / n, 1e-3, 1.0).sum()


class Fixed:
    def __init__(self, arm, name=None):
        self.arm = arm
        self.name = name or f"Fixed RM{AMOUNTS[arm]}"

    def choose(self, x, rng=None):
        return self.arm

    def update(self, *a):
        pass


class UniformRandom:
    name = "Random"

    def choose(self, x, rng):
        return int(rng.integers(K))

    def update(self, *a):
        pass


# ---------------- off-policy evaluation ----------------
def fit_reward_model(X, a, r, degree=2, alpha=1.0):
    poly = PolynomialFeatures(degree, include_bias=False)
    Z = poly.fit_transform(X[:, 1:])
    models = []
    for k in range(K):
        m = Ridge(alpha=alpha)
        mask = a == k
        m.fit(Z[mask], r[mask])
        models.append(m)
    return poly, models


def predict_all(model, X):
    poly, models = model
    Z = poly.transform(X[:, 1:])
    return np.column_stack([m.predict(Z) for m in models])


def evaluate_policy_offline(target_actions, X, a, r, prop, q_hat):
    """IPS / SNIPS / Doubly Robust estimate of a deterministic target policy."""
    n = len(X)
    match = (target_actions == a).astype(float)
    w = match / prop
    ips = np.mean(w * r)
    snips = np.sum(w * r) / max(np.sum(w), 1e-9)
    q_target = q_hat[np.arange(n), target_actions]
    q_logged = q_hat[np.arange(n), a]
    dr = np.mean(q_target + w * (r - q_logged))
    return {"IPS": ips, "SNIPS": snips, "DR": dr}
