"""Synthetic donor simulator (clearly labelled SYNTHETIC).

Observed context : mobile, evening, urgency, photo quality, species match
Hidden           : donor generosity g (never given to the policy)
Action           : suggested ask amount in RM
Outcome          : donate (Bernoulli) -> reward = amount if donated else 0

Assumptions (document these in your submission):
  * Higher urgency, better photo and a species match raise willingness to give.
  * Mobile donors are a bit less willing and more price sensitive.
  * Willingness drops as the ask grows (price sensitivity per doubling).
"""
import numpy as np

AMOUNTS = np.array([5, 10, 20, 50])
FEATURES = ["bias", "mobile", "evening", "urgency", "photo", "species_match"]


def sample_population(n, rng):
    mobile = rng.binomial(1, 0.65, n)
    evening = rng.binomial(1, 0.40, n)
    urgency = rng.beta(2, 3, n)
    photo = rng.beta(3, 3, n)
    match = rng.binomial(1, 0.5, n)
    g = rng.normal(0, 0.5, n)  # hidden generosity
    X = np.column_stack([np.ones(n), mobile, evening, urgency, photo, match])
    return X, g


def donation_prob(X, g):
    """P(donate) for every arm -> shape (n, K)."""
    mobile, evening, urg, photo, match = (X[:, i] for i in range(1, 6))
    base = -0.8 - 0.4 * mobile + 0.3 * evening + 1.4 * urg + 1.0 * photo + 0.8 * match + g
    sens = np.clip(1.6 + 0.9 * mobile - 1.6 * urg - 0.7 * match - 0.6 * photo, 0.15, None)
    logit = base[:, None] - sens[:, None] * np.log2(AMOUNTS / 5)[None, :]
    return 1 / (1 + np.exp(-logit))


def expected_reward(X, g):
    return donation_prob(X, g) * AMOUNTS[None, :]


def draw_reward(X, g, actions, rng):
    p = donation_prob(X, g)[np.arange(len(X)), actions]
    donated = rng.binomial(1, p)
    return donated * AMOUNTS[actions]
