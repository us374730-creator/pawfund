"""Offline experiment on the synthetic donor simulator.
Produces outputs/bandit_regret.png and outputs/results.json
Usage: python run_experiment.py [--rounds 20000] [--seed 0]
"""
import argparse, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pawfund.simulator import AMOUNTS, sample_population, expected_reward, draw_reward
from pawfund.bandit import (LinUCB, LinTS, Fixed, UniformRandom, K,
                            fit_reward_model, predict_all, evaluate_policy_offline)


def online_run(policy, X, g, rng):
    exp = expected_reward(X, g)
    oracle = exp.max(axis=1)
    regret = np.zeros(len(X))
    for t in range(len(X)):
        a = policy.choose(X[t], rng)
        r = draw_reward(X[t:t + 1], g[t:t + 1], np.array([a]), rng)[0]
        policy.update(X[t], a, r)
        regret[t] = oracle[t] - exp[t, a]
    return np.cumsum(regret), exp[np.arange(len(X)), :].shape and None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    X, g = sample_population(args.rounds, rng)
    d = X.shape[1]

    policies = [UniformRandom(), Fixed(0), Fixed(1), Fixed(2), Fixed(3), LinUCB(d), LinTS(d)]
    results, curves = {}, {}
    oracle_total = expected_reward(X, g).max(axis=1).sum()
    for p in policies:
        cum, _ = online_run(p, X, g, np.random.default_rng(args.seed + 1))
        curves[p.name] = cum
        results[p.name] = {
            "cumulative_regret": float(cum[-1]),
            "pct_of_oracle_revenue": float(100 * (oracle_total - cum[-1]) / oracle_total),
        }

    best_fixed = max((v["pct_of_oracle_revenue"], k) for k, v in results.items() if k.startswith("Fixed"))
    lift = {n: results[n]["pct_of_oracle_revenue"] - best_fixed[0] for n in ("LinUCB", "LinTS")}

    # ---- off-policy evaluation: log uniform-random data, learn from half, evaluate on the other half
    n_log = args.rounds
    Xl, gl = sample_population(n_log, rng)
    a_log = rng.integers(K, size=n_log)
    r_log = draw_reward(Xl, gl, a_log, rng)
    half = n_log // 2
    model = fit_reward_model(Xl[:half], a_log[:half], r_log[:half])
    q_hat = predict_all(model, Xl[half:])
    target = q_hat.argmax(axis=1)  # learned greedy policy
    prop = np.full(n_log - half, 1.0 / K)
    est = evaluate_policy_offline(target, Xl[half:], a_log[half:], r_log[half:], prop, q_hat)
    truth = float(expected_reward(Xl[half:], gl[half:])[np.arange(n_log - half), target].mean())
    baseline_true = {f"Fixed RM{AMOUNTS[k]}": float(expected_reward(Xl[half:], gl[half:])[:, k].mean()) for k in range(K)}
    ope = {"estimates": {k: float(v) for k, v in est.items()}, "true_value": truth, "fixed_true_values": baseline_true}

    out = {"rounds": args.rounds, "online": results, "lift_vs_best_fixed_pct_points": lift,
           "best_fixed": best_fixed[1], "off_policy_evaluation": ope}
    with open("outputs/results.json", "w") as f:
        json.dump(out, f, indent=2)

    plt.figure(figsize=(8, 5))
    for name, c in curves.items():
        plt.plot(c, label=name, lw=2 if name in ("LinUCB", "LinTS") else 1)
    plt.xlabel("Donor sessions"); plt.ylabel("Cumulative regret (RM)")
    plt.title("Ask-amount bandit vs fixed policies (synthetic donors)")
    plt.legend(); plt.tight_layout(); plt.savefig("outputs/bandit_regret.png", dpi=150)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
