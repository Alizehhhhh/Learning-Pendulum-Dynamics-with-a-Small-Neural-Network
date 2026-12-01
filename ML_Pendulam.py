"""
Week 1: Pendulum simulation, small-angle comparison, and dataset creation.

Run:  python week1_pendulum.py
Needs: pip install numpy scipy matplotlib

Produces:
  figures/fig1_true_vs_small_angle.png
  figures/fig2_error_vs_angle.png
  pendulum_data.npz   (train/test (current state -> next state) pairs)
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# ----------------------------------------------------------------------
# 1. Constants and time grid
# ----------------------------------------------------------------------
g, L = 9.81, 1.0                 # gravity (m/s^2), pendulum length (m)
w0 = np.sqrt(g / L)              # natural frequency for small angles
T, dt = 10.0, 0.02               # total time (s), time step (s)
t = np.arange(0, T, dt)          # 500 time points

os.makedirs("figures", exist_ok=True)


# ----------------------------------------------------------------------
# 2. The two solutions
# ----------------------------------------------------------------------
def pendulum(t, y):
    """Full pendulum equation: theta'' = -(g/L) sin(theta)."""
    theta, omega = y
    return [omega, -(g / L) * np.sin(theta)]


def true_solution(theta0_deg):
    """'Ground truth': numerical solution of the full equation."""
    theta0 = np.radians(theta0_deg)
    sol = solve_ivp(pendulum, (0, T), [theta0, 0.0],
                    t_eval=t, rtol=1e-9, atol=1e-9)
    return sol.y[0], sol.y[1]    # angle, angular velocity


def small_angle(theta0_deg):
    """Small-angle formula: theta(t) = theta0 * cos(w0 * t)."""
    return np.radians(theta0_deg) * np.cos(w0 * t)


# ----------------------------------------------------------------------
# 3. Compare across starting angles
# ----------------------------------------------------------------------
angles = [10, 30, 60, 90, 120]
max_errors = []

fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
axes = axes.flatten()

for ax, a in zip(axes, angles):
    theta_true, _ = true_solution(a)
    theta_small = small_angle(a)
    err = np.max(np.abs(theta_true - theta_small))   # radians
    max_errors.append(err)

    ax.plot(t, np.degrees(theta_true), label="True (numerical)")
    ax.plot(t, np.degrees(theta_small), "--", label="Small-angle formula")
    ax.set_title(f"Start angle = {a}°")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Angle (degrees)")
    ax.legend(fontsize=8)

axes[-1].axis("off")             # 5 plots in a 2x3 grid, hide the empty one
fig.tight_layout()
fig.savefig("figures/fig1_true_vs_small_angle.png", dpi=200)

# Figure 2: error vs. starting angle
plt.figure(figsize=(6, 4))
plt.plot(angles, np.degrees(max_errors), "o-")
plt.xlabel("Starting angle (degrees)")
plt.ylabel("Max error of small-angle formula (degrees)")
plt.title("Small-angle formula error vs. starting angle")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("figures/fig2_error_vs_angle.png", dpi=200)

print("Max error of small-angle formula (degrees):")
for a, e in zip(angles, max_errors):
    print(f"  {a:>3}°  ->  {np.degrees(e):7.2f}°")

# Sanity check: at 5 degrees the formula should be nearly perfect
theta_true_5, _ = true_solution(5)
print("\nSanity check at 5°: max error =",
      f"{np.degrees(np.max(np.abs(theta_true_5 - small_angle(5)))):.3f}°")


# ----------------------------------------------------------------------
# 4. Build the dataset: (current state) -> (next state)
# ----------------------------------------------------------------------
def make_pairs(theta0_deg):
    theta, omega = true_solution(theta0_deg)
    states = np.stack([theta, omega], axis=1)       # shape (steps, 2)
    return states[:-1], states[1:]                  # current, next


test_angles = [45, 100]                              # NEVER trained on
all_angles = list(range(5, 125, 5))                  # 5, 10, ..., 120
train_angles = [a for a in all_angles if a not in test_angles]

X_train, Y_train, X_test, Y_test = [], [], [], []
for a in train_angles:
    x, y = make_pairs(a)
    X_train.append(x); Y_train.append(y)
for a in test_angles:
    x, y = make_pairs(a)
    X_test.append(x); Y_test.append(y)

X_train, Y_train = np.concatenate(X_train), np.concatenate(Y_train)
X_test, Y_test = np.concatenate(X_test), np.concatenate(Y_test)

np.savez("pendulum_data.npz",
         X_train=X_train, Y_train=Y_train,
         X_test=X_test, Y_test=Y_test,
         dt=dt, g=g, L=L)

print(f"\nTrain pairs: {X_train.shape[0]}  |  Test pairs: {X_test.shape[0]}")
print("Saved pendulum_data.npz")
plt.show()

"""
Week 2: Train a small neural network (MLP) to predict pendulum motion.

Run:  python week2_train.py          (full experiments, a few minutes on CPU)
      QUICK=1 python week2_train.py  (fast test run; Windows: set QUICK=1 first)

Needs: pip install torch numpy matplotlib   (install the CPU build from pytorch.org)
Needs pendulum_data.npz from week1_pendulum.py in the same folder.

Experiments:
  - training-set size:  100, 1,000, 10,000 pairs
  - measurement noise:  0, 0.01, 0.05 (std, in rad and rad/s)
  - 5 random seeds per setting
  - tested ONLY on starting angles never seen in training (45 and 100 degrees)

Metrics:
  - one-step RMSE: predict the next state from a true current state
  - rollout RMSE : feed the model's own predictions back in for the full 10 s
  - energy drift : how much the model's energy wanders during rollout
  - baseline     : the small-angle formula, evaluated the same way

Outputs:
  results_raw.csv, results_summary.csv
  figures/fig3_error_vs_data_and_noise.png
  figures/fig4_rollout_and_energy.png
"""

import csv
import os
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------
# 1. Settings
# ----------------------------------------------------------------------
QUICK = os.environ.get("QUICK") == "1"

DATA_SIZES = [100, 1000, 10000]
NOISE_LEVELS = [0.0, 0.01, 0.05]
SEEDS = [0] if QUICK else [0, 1, 2, 3, 4]
STEPS = 300 if QUICK else 3000        # gradient steps per training run
HIDDEN = 64
LR = 2e-3

os.makedirs("figures", exist_ok=True)

# ----------------------------------------------------------------------
# 2. Load data
# ----------------------------------------------------------------------
data = np.load("pendulum_data.npz")
X_train, Y_train = data["X_train"], data["Y_train"]
X_test, Y_test = data["X_test"], data["Y_test"]
dt, g, L = float(data["dt"]), float(data["g"]), float(data["L"])
w0 = np.sqrt(g / L)

# Normalization constants come from the (clean) training set only
x_mean = X_train.mean(axis=0)
x_std = X_train.std(axis=0)
d_std = (Y_train - X_train).std(axis=0)

x_mean_t = torch.tensor(x_mean, dtype=torch.float32)
x_std_t = torch.tensor(x_std, dtype=torch.float32)
d_std_t = torch.tensor(d_std, dtype=torch.float32)

# Split the test set back into its two full trajectories (45 and 100 degrees)
N_TEST_TRAJ = 2
n_per = len(X_test) // N_TEST_TRAJ
true_trajs = []
for i in range(N_TEST_TRAJ):
    s, e = i * n_per, (i + 1) * n_per
    traj = np.vstack([X_test[s:e], Y_test[e - 1:e]])   # (n_per + 1, 2)
    true_trajs.append(traj)
t_traj = np.arange(n_per + 1) * dt


def energy(states):
    """Energy per unit (mass * L^2): kinetic + potential."""
    theta, omega = states[..., 0], states[..., 1]
    return 0.5 * omega ** 2 + (g / L) * (1 - np.cos(theta))


# ----------------------------------------------------------------------
# 3. Model
# ----------------------------------------------------------------------
class MLP(nn.Module):
    """Small MLP: normalized state -> normalized change in state."""

    def __init__(self, hidden=HIDDEN):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 2),
        )

    def forward(self, x):
        return self.net(x)


def step(model, x):
    """Predict the next state from the current state (raw units in and out)."""
    return x + d_std_t * model((x - x_mean_t) / x_std_t)


def train_model(n, noise, seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    idx = rng.choice(len(X_train), size=n, replace=False)
    x = X_train[idx] + rng.normal(0, noise, (n, 2))     # noisy measurements
    y = Y_train[idx] + rng.normal(0, noise, (n, 2))

    xin = torch.tensor((x - x_mean) / x_std, dtype=torch.float32)
    target = torch.tensor((y - x) / d_std, dtype=torch.float32)

    model = MLP()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.MSELoss()
    batch = min(128, n)

    for _ in range(STEPS):
        b = torch.randint(0, n, (batch,))
        loss = loss_fn(model(xin[b]), target[b])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


# ----------------------------------------------------------------------
# 4. Evaluation
# ----------------------------------------------------------------------
def rollout(model, x0, n_steps):
    x = torch.tensor(x0, dtype=torch.float32)
    traj = [x.numpy().copy()]
    with torch.no_grad():
        for _ in range(n_steps):
            x = step(model, x)
            traj.append(x.numpy().copy())
    return np.array(traj)


def evaluate(model):
    # One-step error on clean held-out data
    with torch.no_grad():
        pred = step(model, torch.tensor(X_test, dtype=torch.float32)).numpy()
    onestep = float(np.sqrt(np.mean((pred - Y_test) ** 2)))

    # Long-term rollout error and energy drift, averaged over test angles
    roll_errs, drifts = [], []
    for traj in true_trajs:
        pred_traj = rollout(model, traj[0], n_per)
        roll_errs.append(np.sqrt(np.mean((pred_traj[:, 0] - traj[:, 0]) ** 2)))
        e0 = energy(traj[0])
        drifts.append(np.mean(np.abs(energy(pred_traj) - e0)) / e0)
    return onestep, float(np.mean(roll_errs)), float(np.mean(drifts))


# Baseline: small-angle formula (rollout error on theta only)
baseline_errs = []
for traj in true_trajs:
    theta_small = traj[0, 0] * np.cos(w0 * t_traj)
    baseline_errs.append(np.sqrt(np.mean((theta_small - traj[:, 0]) ** 2)))
baseline = float(np.mean(baseline_errs))
print(f"Small-angle formula rollout RMSE (rad): {baseline:.4f}\n")

# ----------------------------------------------------------------------
# 5. Run all experiments
# ----------------------------------------------------------------------
results = []
kept_models = {}     # models kept for plotting: largest data size, seed 0
total = len(DATA_SIZES) * len(NOISE_LEVELS) * len(SEEDS)
run = 0

for n in DATA_SIZES:
    for noise in NOISE_LEVELS:
        for seed in SEEDS:
            run += 1
            model = train_model(n, noise, seed)
            onestep, roll, drift = evaluate(model)
            results.append(dict(n=n, noise=noise, seed=seed,
                                onestep_rmse=onestep,
                                rollout_rmse=roll,
                                energy_drift=drift))
            if n == max(DATA_SIZES) and seed == SEEDS[0]:
                kept_models[noise] = model
            print(f"[{run}/{total}] n={n:<6} noise={noise:<5} seed={seed}  "
                  f"1-step={onestep:.5f}  rollout={roll:.4f}  drift={drift:.3f}")

# Save raw results
with open("results_raw.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
    w.writeheader()
    w.writerows(results)

# Summary: mean and std over seeds
summary = []
for n in DATA_SIZES:
    for noise in NOISE_LEVELS:
        rows = [r for r in results if r["n"] == n and r["noise"] == noise]
        entry = dict(n=n, noise=noise)
        for key in ["onestep_rmse", "rollout_rmse", "energy_drift"]:
            vals = np.array([r[key] for r in rows])
            entry[key + "_mean"] = vals.mean()
            entry[key + "_std"] = vals.std()
        summary.append(entry)

with open("results_summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
    w.writeheader()
    w.writerows(summary)

# ----------------------------------------------------------------------
# 6. Figure 3: error vs data size, one line per noise level
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for noise in NOISE_LEVELS:
    rows = [s for s in summary if s["noise"] == noise]
    ns = [s["n"] for s in rows]
    for ax, key, title in [(axes[0], "onestep_rmse", "One-step error"),
                           (axes[1], "rollout_rmse", "Long-term rollout error")]:
        ax.errorbar(ns, [s[key + "_mean"] for s in rows],
                    yerr=[s[key + "_std"] for s in rows],
                    marker="o", capsize=3, label=f"noise = {noise}")
        ax.set_title(title)

axes[1].axhline(baseline, color="k", linestyle="--", label="Small-angle formula")
for ax in axes:
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Number of training pairs")
    ax.set_ylabel("RMSE (rad for angle; mixed units for one-step)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("figures/fig3_error_vs_data_and_noise.png", dpi=200)

# ----------------------------------------------------------------------
# 7. Figure 4: example rollout and energy over time (100 degree test angle)
# ----------------------------------------------------------------------
traj = true_trajs[1]                                  # 100 degrees
theta_small = traj[0, 0] * np.cos(w0 * t_traj)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(t_traj, np.degrees(traj[:, 0]), "k", linewidth=2, label="True")
axes[0].plot(t_traj, np.degrees(theta_small), "--", color="gray",
             label="Small-angle formula")
axes[1].plot(t_traj, energy(traj), "k", linewidth=2, label="True")

for noise, model in kept_models.items():
    pred = rollout(model, traj[0], n_per)
    axes[0].plot(t_traj, np.degrees(pred[:, 0]), label=f"MLP, noise={noise}")
    axes[1].plot(t_traj, energy(pred), label=f"MLP, noise={noise}")

axes[0].set_title("Angle: start = 100° (unseen in training)")
axes[0].set_xlabel("Time (s)")
axes[0].set_ylabel("Angle (degrees)")
axes[1].set_title("Energy over time (should stay constant)")
axes[1].set_xlabel("Time (s)")
axes[1].set_ylabel("Energy per unit m·L² (J/(kg·m²))")
for ax in axes:
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("figures/fig4_rollout_and_energy.png", dpi=200)

print("\nSaved results_raw.csv, results_summary.csv and figures in ./figures")
plt.show()

"""
Week 3: Turn your results into paper-ready tables, figures, and numbers.

Run:  python week3_paper_assets.py          (full)
      QUICK=1 python week3_paper_assets.py  (fast test of Part B)

Needs: numpy, matplotlib (Part A); torch as well for Part B.
Needs pendulum_data.npz (week1) and results_summary.csv (week2) in this folder.

Part A (no PyTorch needed)
  - results_table.md / results_table.tex : results tables for your paper
  - figures/fig5_error_vs_noise.png      : rollout error and energy drift vs noise
  - key_numbers.txt                      : the facts to quote in Results/Discussion

Part B (needs PyTorch)
  - Retrains the largest-data models with the SAME seeds as week2 (same results)
  - figures/fig6_error_vs_time.png       : how rollout error grows with time
  - horizon_summary.csv                  : time until error exceeds 0.1 rad
"""

import csv
import os
import numpy as np
import matplotlib.pyplot as plt

QUICK = os.environ.get("QUICK") == "1"
os.makedirs("figures", exist_ok=True)

# ----------------------------------------------------------------------
# Shared setup: load data, rebuild test trajectories, small-angle baseline
# ----------------------------------------------------------------------
data = np.load("pendulum_data.npz")
X_train, Y_train = data["X_train"], data["Y_train"]
X_test, Y_test = data["X_test"], data["Y_test"]
dt, g, L = float(data["dt"]), float(data["g"]), float(data["L"])
w0 = np.sqrt(g / L)

TEST_ANGLES = [45, 100]                       # must match week1
N_TEST_TRAJ = len(TEST_ANGLES)
n_per = len(X_test) // N_TEST_TRAJ
true_trajs = []
for i in range(N_TEST_TRAJ):
    s, e = i * n_per, (i + 1) * n_per
    true_trajs.append(np.vstack([X_test[s:e], Y_test[e - 1:e]]))
t_traj = np.arange(n_per + 1) * dt

baseline_by_angle = []
for traj in true_trajs:
    small = traj[0, 0] * np.cos(w0 * t_traj)
    baseline_by_angle.append(np.sqrt(np.mean((small - traj[:, 0]) ** 2)))
baseline = float(np.mean(baseline_by_angle))

# ----------------------------------------------------------------------
# PART A: tables, noise figure, key numbers
# ----------------------------------------------------------------------
with open("results_summary.csv") as f:
    summary = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]
for s in summary:
    s["n"] = int(s["n"])

DATA_SIZES = sorted({s["n"] for s in summary})
NOISE_LEVELS = sorted({s["noise"] for s in summary})


def get(n, noise):
    return next(s for s in summary if s["n"] == n and s["noise"] == noise)


def pm(m, s, latex=False):
    sep = " \\pm " if latex else " ± "
    return f"{m:.2e}{sep}{s:.1e}"


# --- Tables (Markdown + LaTeX) ---------------------------------------
md = ["| Training pairs | Noise (std) | One-step RMSE | Rollout RMSE (rad) | Relative energy drift |",
      "|---|---|---|---|---|"]
tex = ["\\begin{tabular}{rrccc}", "\\hline",
       "Training pairs & Noise & One-step RMSE & Rollout RMSE (rad) & Energy drift \\\\",
       "\\hline"]
for n in DATA_SIZES:
    for nz in NOISE_LEVELS:
        r = get(n, nz)
        cols = [pm(r[k + "_mean"], r[k + "_std"]) for k in
                ["onestep_rmse", "rollout_rmse", "energy_drift"]]
        md.append(f"| {n} | {nz} | " + " | ".join(cols) + " |")
        cols_tex = [pm(r[k + "_mean"], r[k + "_std"], latex=True) for k in
                    ["onestep_rmse", "rollout_rmse", "energy_drift"]]
        tex.append("{} & {} & ${}$ & ${}$ & ${}$ \\\\".format(n, nz, *cols_tex))
tex += ["\\hline", "\\end{tabular}"]
md.append("")
md.append(f"Small-angle formula baseline rollout RMSE: {baseline:.2e} rad")

with open("results_table.md", "w", encoding="utf-8") as f:
    f.write("\n".join(md))
with open("results_table.tex", "w", encoding="utf-8") as f:
    f.write("\n".join(tex))

# --- Figure 5: error vs noise ----------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
xs = np.arange(len(NOISE_LEVELS))
for n in DATA_SIZES:
    rows = [get(n, nz) for nz in NOISE_LEVELS]
    for ax, key in [(axes[0], "rollout_rmse"), (axes[1], "energy_drift")]:
        ax.errorbar(xs, [r[key + "_mean"] for r in rows],
                    yerr=[r[key + "_std"] for r in rows],
                    marker="o", capsize=3, label=f"{n} training pairs")
axes[0].axhline(baseline, color="k", linestyle="--", label="Small-angle formula")
axes[0].set_title("Long-term rollout error")
axes[0].set_ylabel("Rollout RMSE of angle (rad)")
axes[1].set_title("Energy drift during rollout")
axes[1].set_ylabel("Mean relative energy error")
for ax in axes:
    ax.set_xticks(xs)
    ax.set_xticklabels([str(nz) for nz in NOISE_LEVELS])
    ax.set_xlabel("Measurement noise (std, rad and rad/s)")
    ax.set_yscale("log")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("figures/fig5_error_vs_noise.png", dpi=200)

# --- Key numbers (facts only; you write the interpretation) -----------
lines = ["KEY NUMBERS FOR THE RESULTS SECTION", "=" * 40,
         f"Small-angle formula rollout RMSE (mean over {TEST_ANGLES} deg): {baseline:.3e} rad", ""]
for nz in NOISE_LEVELS:
    lo, hi = get(min(DATA_SIZES), nz), get(max(DATA_SIZES), nz)
    lines.append(f"Noise {nz}: rollout RMSE {lo['rollout_rmse_mean']:.3e} rad with "
                 f"{min(DATA_SIZES)} pairs -> {hi['rollout_rmse_mean']:.3e} rad with "
                 f"{max(DATA_SIZES)} pairs "
                 f"(x{lo['rollout_rmse_mean'] / hi['rollout_rmse_mean']:.1f} change)")
lines.append("")
nmax = max(DATA_SIZES)
for nz in NOISE_LEVELS:
    r = get(nmax, nz)
    lines.append(f"{nmax} pairs, noise {nz}: one-step {r['onestep_rmse_mean']:.3e}, "
                 f"rollout {r['rollout_rmse_mean']:.3e} rad "
                 f"(rollout/one-step ratio = {r['rollout_rmse_mean'] / r['onestep_rmse_mean']:.0f}), "
                 f"energy drift {r['energy_drift_mean']:.3e}")
best = min(summary, key=lambda s: s["rollout_rmse_mean"])
lines += ["", f"Best rollout setting: n={best['n']}, noise={best['noise']}, "
              f"RMSE {best['rollout_rmse_mean']:.3e} rad",
          "That is " + ("LOWER" if best["rollout_rmse_mean"] < baseline else "HIGHER") +
          f" than the small-angle baseline ({baseline:.3e} rad).",
          "", "Note: report only what these numbers show, and say 'on 2 held-out angles, 5 seeds'."]
with open("key_numbers.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

print("Part A done: results_table.md, results_table.tex, key_numbers.txt, "
      "figures/fig5_error_vs_noise.png")
print("\n".join(lines))


# ----------------------------------------------------------------------
# PART B: rollout error as a function of time (needs PyTorch)
# ----------------------------------------------------------------------
def horizon_experiment():
    import torch
    import torch.nn as nn

    N = max(DATA_SIZES)
    NOISES = [0.0, 0.01, 0.05]
    SEEDS = [0] if QUICK else [0, 1, 2, 3, 4]
    STEPS = 300 if QUICK else 3000        # must match week2 to reproduce its models
    HIDDEN, LR, THRESH = 64, 2e-3, 0.1    # THRESH: error (rad) that counts as "diverged"

    x_mean = X_train.mean(axis=0)
    x_std = X_train.std(axis=0)
    d_std = (Y_train - X_train).std(axis=0)
    x_mean_t = torch.tensor(x_mean, dtype=torch.float32)
    x_std_t = torch.tensor(x_std, dtype=torch.float32)
    d_std_t = torch.tensor(d_std, dtype=torch.float32)

    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(2, HIDDEN), nn.Tanh(),
                nn.Linear(HIDDEN, HIDDEN), nn.Tanh(),
                nn.Linear(HIDDEN, 2))

        def forward(self, x):
            return self.net(x)

    def step(model, x):
        return x + d_std_t * model((x - x_mean_t) / x_std_t)

    def train(n, noise, seed):
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        idx = rng.choice(len(X_train), size=n, replace=False)
        x = X_train[idx] + rng.normal(0, noise, (n, 2))
        y = Y_train[idx] + rng.normal(0, noise, (n, 2))
        xin = torch.tensor((x - x_mean) / x_std, dtype=torch.float32)
        target = torch.tensor((y - x) / d_std, dtype=torch.float32)
        model = MLP()
        opt = torch.optim.Adam(model.parameters(), lr=LR)
        loss_fn = nn.MSELoss()
        batch = min(128, n)
        for _ in range(STEPS):
            b = torch.randint(0, n, (batch,))
            loss = loss_fn(model(xin[b]), target[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        return model

    def rollout(model, x0, n_steps):
        x = torch.tensor(x0, dtype=torch.float32)
        out = [x.numpy().copy()]
        with torch.no_grad():
            for _ in range(n_steps):
                x = step(model, x)
                out.append(x.numpy().copy())
        return np.array(out)

    # errs[noise][seed, test_trajectory, time] = |predicted angle - true angle|
    errs = {nz: np.zeros((len(SEEDS), N_TEST_TRAJ, n_per + 1)) for nz in NOISES}
    for nz in NOISES:
        for si, seed in enumerate(SEEDS):
            model = train(N, nz, seed)
            for ti, traj in enumerate(true_trajs):
                pred = rollout(model, traj[0], n_per)
                errs[nz][si, ti] = np.abs(pred[:, 0] - traj[:, 0])
            print(f"  trained noise={nz} seed={seed}")

    # Figure 6: error vs time, one panel per test angle
    floor = 1e-6
    fig, axes = plt.subplots(1, N_TEST_TRAJ, figsize=(11, 4), sharey=True)
    for ti, ax in enumerate(axes):
        for nz in NOISES:
            e = errs[nz][:, ti]
            mean, sd = e.mean(axis=0), e.std(axis=0)
            ax.plot(t_traj, np.maximum(mean, floor), label=f"MLP, noise={nz}")
            ax.fill_between(t_traj, np.maximum(mean - sd, floor),
                            np.maximum(mean + sd, floor), alpha=0.2)
        small = true_trajs[ti][0, 0] * np.cos(w0 * t_traj)
        base = np.abs(small - true_trajs[ti][:, 0])
        ax.plot(t_traj, np.maximum(base, floor), "k--", label="Small-angle formula")
        ax.axhline(THRESH, color="gray", linestyle=":", linewidth=1)
        ax.set_yscale("log")
        ax.set_title(f"Start angle = {TEST_ANGLES[ti]}° (unseen in training)")
        ax.set_xlabel("Time (s)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Absolute angle error (rad)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("figures/fig6_error_vs_time.png", dpi=200)

    # Time until the error first exceeds THRESH
    def diverge_time(err):
        above = err > THRESH
        return t_traj[np.argmax(above)] if above.any() else np.nan

    rows = []
    for ti in range(N_TEST_TRAJ):
        base = np.abs(true_trajs[ti][0, 0] * np.cos(w0 * t_traj) - true_trajs[ti][:, 0])
        rows.append(dict(model="small-angle formula", noise="", test_angle=TEST_ANGLES[ti],
                         mean_time_s=diverge_time(base), seeds_never_diverged="-"))
        for nz in NOISES:
            times = [diverge_time(errs[nz][si, ti]) for si in range(len(SEEDS))]
            never = int(np.sum(np.isnan(times)))
            valid = [x for x in times if not np.isnan(x)]
            rows.append(dict(model="MLP", noise=nz, test_angle=TEST_ANGLES[ti],
                             mean_time_s=float(np.mean(valid)) if valid else np.nan,
                             seeds_never_diverged=f"{never}/{len(SEEDS)}"))
    with open("horizon_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"\nTime until error exceeds {THRESH} rad (nan = never, within {t_traj[-1]:.0f} s):")
    for r in rows:
        print(f"  {r['model']:<20} noise={r['noise']!s:<5} angle={r['test_angle']:<4} "
              f"time={r['mean_time_s']:.2f}s  never diverged: {r['seeds_never_diverged']}")
    print("\nPart B done: figures/fig6_error_vs_time.png, horizon_summary.csv")


try:
    import torch  # noqa: F401
except ImportError:
    print("\nPyTorch not found: skipped Part B. Install it to make fig6 and horizon_summary.csv.")
else:
    print("\nRunning Part B (retraining models, takes a minute or two)...")
    horizon_experiment()

plt.show()