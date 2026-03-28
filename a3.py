import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import shap

# ─────────────────────────────────────────────
# 1. DATA PREPARATION & ENVIRONMENT SETUP
# ─────────────────────────────────────────────
df = pd.read_csv('../RL_a2/DOB_NOW__Safety_Boiler_20260304.csv', low_memory=False)

# Original A2 features
df['has_defect']         = (df['Defects Exist'] == 'Yes').astype(int)
df['is_recurrent']       = (df['Report Type'] != 'Initial').astype(int)
df['is_high_pressure']   = (df['Pressure Type'] == 'High Pressure').astype(int)
df['neighborhood_risk']  = df.groupby('Bin Number')['has_defect'].transform('mean')

# New A3 features (gives us 7 total → top-5 Shapley selection is meaningful)
df['is_internal']        = (df['Inspection Type'] == 'Internal').astype(int)
df['has_lff_45']         = (pd.to_numeric(df['LFF (45 Days)'], errors='coerce').fillna(0) > 0).astype(int)
df['has_lff_180']        = (pd.to_numeric(df['LFF (180 Days)'], errors='coerce').fillna(0) > 0).astype(int)
df['has_civil_penalty']  = df['Report Status'].str.contains('Civil Penalt', na=False).astype(int)

# Boiler-level inspection count (normalised 0-1 by max)
boiler_counts = df.groupby('Boiler ID')['Boiler ID'].transform('count')
df['boiler_count_norm']  = boiler_counts / boiler_counts.max()

FEATURE_NAMES = [
    'is_recurrent', 'is_high_pressure', 'neighborhood_risk',
    'is_internal', 'has_lff_45', 'has_lff_180', 'boiler_count_norm'
]
env_data = df[FEATURE_NAMES + ['has_defect']].dropna()

train_data, test_data = train_test_split(env_data, test_size=0.2, random_state=42)
states_data   = train_data[FEATURE_NAMES].values
defects_data  = train_data['has_defect'].values
test_states   = test_data[FEATURE_NAMES].values
test_defects  = test_data['has_defect'].values

STATE_DIM  = len(FEATURE_NAMES)   # 7
ACTION_DIM = 2                    # 0 = Defer, 1 = Inspect

print(f"Environment loaded: {len(env_data)} records, {STATE_DIM} features, "
      f"{defects_data.mean():.1%} defect rate\n")

# Reward structure (from A2)
REWARDS = dict(tp=907.5, fp=-92.5, fn=-2470.0, tn=30.0)

def compute_reward(action, defect, r=REWARDS):
    if   action == 1 and defect == 1: return r['tp']
    elif action == 1 and defect == 0: return r['fp']
    elif action == 0 and defect == 1: return r['fn']
    else:                              return r['tn']

# ─────────────────────────────────────────────
# 2. NETWORK ARCHITECTURES
# ─────────────────────────────────────────────
class PolicyNet(nn.Module):
    """Two-layer policy network for REINFORCE."""
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 64), nn.ReLU(),
            nn.Linear(64, 64),        nn.ReLU(),
            nn.Linear(64, action_dim)
        )
    def forward(self, x):
        return torch.softmax(self.net(x), dim=-1)

class ValueNet(nn.Module):
    """Two-layer baseline (critic) network."""
    def __init__(self, state_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 64), nn.ReLU(),
            nn.Linear(64, 64),        nn.ReLU(),
            nn.Linear(64, 1)
        )
    def forward(self, x):
        return self.net(x)

class DQN(nn.Module):
    """Two-layer Q-network (same architecture as A2)."""
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 64), nn.ReLU(),
            nn.Linear(64, 64),        nn.ReLU(),
            nn.Linear(64, action_dim)
        )
    def forward(self, x):
        return self.net(x)

class ReplayBuffer:
    def __init__(self, capacity=5000):
        self.buffer = deque(maxlen=capacity)
    def push(self, *args):
        self.buffer.append(args)
    def sample(self, batch_size):
        return random.sample(self.buffer, batch_size)
    def __len__(self):
        return len(self.buffer)

# ─────────────────────────────────────────────
# 3. TRAIN REINFORCE WITH BASELINE
# ─────────────────────────────────────────────
TRAINING_STEPS = 10_000
LOG_INTERVAL   = 500   # log average reward every N steps
GAMMA          = 0.99

policy_net   = PolicyNet(STATE_DIM, ACTION_DIM)
value_net    = ValueNet(STATE_DIM)
pol_opt      = optim.Adam(policy_net.parameters(), lr=1e-3)
val_opt      = optim.Adam(value_net.parameters(),  lr=1e-3)
mse_loss     = nn.MSELoss()

reinforce_log = []   # (step, avg_reward_last_500)
window_rewards = []

print(f"Training REINFORCE ({TRAINING_STEPS} steps) …")
for step in range(TRAINING_STEPS):
    idx    = random.randint(0, len(states_data) - 1)
    state  = torch.FloatTensor(states_data[idx])
    defect = int(defects_data[idx])

    probs  = policy_net(state)
    dist   = torch.distributions.Categorical(probs)
    action = dist.sample()

    reward    = compute_reward(action.item(), defect)
    value     = value_net(state)
    advantage = reward - value.item()

    pol_loss = -dist.log_prob(action) * advantage
    val_loss = mse_loss(value, torch.tensor([[reward]], dtype=torch.float32))

    pol_opt.zero_grad(); pol_loss.backward(); pol_opt.step()
    val_opt.zero_grad(); val_loss.backward(); val_opt.step()

    window_rewards.append(reward)
    if (step + 1) % LOG_INTERVAL == 0:
        reinforce_log.append((step + 1, np.mean(window_rewards)))
        window_rewards = []

print("REINFORCE training complete.\n")

# ─────────────────────────────────────────────
# 4. TRAIN DQN (FROM A2, EXTENDED TO 7 FEATURES)
# ─────────────────────────────────────────────
dqn_net    = DQN(STATE_DIM, ACTION_DIM)
dqn_opt    = optim.Adam(dqn_net.parameters(), lr=1e-3)
memory     = ReplayBuffer(5000)
epsilon    = 1.0
EPS_DECAY  = 0.999
EPS_MIN    = 0.05
BATCH      = 64

dqn_log       = []
window_rewards = []

print(f"Training DQN ({TRAINING_STEPS} steps) …")
for step in range(TRAINING_STEPS):
    idx    = random.randint(0, len(states_data) - 1)
    state  = torch.FloatTensor(states_data[idx])
    defect = int(defects_data[idx])

    if random.random() < epsilon:
        action = random.randint(0, ACTION_DIM - 1)
    else:
        with torch.no_grad():
            action = torch.argmax(dqn_net(state)).item()

    reward     = compute_reward(action, defect)
    next_state = torch.zeros(STATE_DIM)
    memory.push(state, action, reward, next_state, True)

    if len(memory) >= BATCH:
        batch = memory.sample(BATCH)
        bs, ba, br, bns, bd = zip(*batch)
        bs  = torch.stack(bs)
        ba  = torch.tensor(ba, dtype=torch.int64).unsqueeze(1)
        br  = torch.tensor(br, dtype=torch.float32)
        q   = dqn_net(bs).gather(1, ba).squeeze()
        loss = mse_loss(q, br)
        dqn_opt.zero_grad(); loss.backward(); dqn_opt.step()

    epsilon = max(EPS_MIN, epsilon * EPS_DECAY)

    window_rewards.append(reward)
    if (step + 1) % LOG_INTERVAL == 0:
        dqn_log.append((step + 1, np.mean(window_rewards)))
        window_rewards = []

print("DQN training complete.\n")

# ─────────────────────────────────────────────
# 5. EVALUATE BOTH AGENTS ON TEST SET
# ─────────────────────────────────────────────
def evaluate(net, states, defects, is_policy=False):
    actions, rewards = [], []
    for s, d in zip(states, defects):
        t = torch.FloatTensor(s)
        with torch.no_grad():
            out    = net(t)
            action = torch.argmax(out).item()
        actions.append(action)
        rewards.append(compute_reward(action, int(d)))
    return np.array(actions), np.array(rewards)

def cm(actions, defects):
    tp = np.sum((actions==1)&(defects==1))
    fp = np.sum((actions==1)&(defects==0))
    tn = np.sum((actions==0)&(defects==0))
    fn = np.sum((actions==0)&(defects==1))
    return tp, fp, tn, fn

r_actions, r_rewards = evaluate(policy_net, test_states, test_defects, is_policy=True)
d_actions, d_rewards = evaluate(dqn_net,    test_states, test_defects)

r_tp, r_fp, r_tn, r_fn = cm(r_actions, test_defects)
d_tp, d_fp, d_tn, d_fn = cm(d_actions, test_defects)

def precision(tp, fp): return tp/(tp+fp) if tp+fp > 0 else 0
def recall(tp, fn):    return tp/(tp+fn) if tp+fn > 0 else 0
def f1(tp, fp, fn):
    p, r = precision(tp,fp), recall(tp,fn)
    return 2*p*r/(p+r) if p+r > 0 else 0

print("═"*62)
print(f"{'Metric':<25} │ {'REINFORCE':>15} │ {'DQN':>15}")
print("─"*62)
for label, rv, dv in [
    ("Total Reward",      f"${r_rewards.sum():>12,.0f}",  f"${d_rewards.sum():>12,.0f}"),
    ("Avg Reward / step", f"{r_rewards.mean():>15.2f}",   f"{d_rewards.mean():>15.2f}"),
    ("Inspections",       f"{r_actions.sum():>15}",       f"{d_actions.sum():>15}"),
    ("True Positives",    f"{r_tp:>15}",                  f"{d_tp:>15}"),
    ("False Positives",   f"{r_fp:>15}",                  f"{d_fp:>15}"),
    ("True Negatives",    f"{r_tn:>15}",                  f"{d_tn:>15}"),
    ("False Negatives",   f"{r_fn:>15}",                  f"{d_fn:>15}"),
    ("Precision",         f"{precision(r_tp,r_fp):>15.3f}", f"{precision(d_tp,d_fp):>15.3f}"),
    ("Recall",            f"{recall(r_tp,r_fn):>15.3f}",  f"{recall(d_tp,d_fn):>15.3f}"),
    ("F1 Score",          f"{f1(r_tp,r_fp,r_fn):>15.3f}", f"{f1(d_tp,d_fp,d_fn):>15.3f}"),
]:
    print(f"{label:<25} │ {rv} │ {dv}")
print("═"*62)

# ─────────────────────────────────────────────
# 6. PLOT 1 – LEARNING CURVES (REINFORCE vs DQN)
# ─────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 4))
steps_r, avgs_r = zip(*reinforce_log)
steps_d, avgs_d = zip(*dqn_log)
ax.plot(steps_r, avgs_r, label='REINFORCE + Baseline', color='steelblue', lw=2)
ax.plot(steps_d, avgs_d, label='DQN',                  color='darkorange', lw=2)
ax.axhline(0, color='grey', lw=0.8, ls='--')
ax.set_xlabel('Training Step')
ax.set_ylabel(f'Avg Reward (per {LOG_INTERVAL}-step window)')
ax.set_title('Policy Gradient vs DQN – Learning Curves')
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('learning_curves.png', dpi=150)
plt.show()
print("Saved learning_curves.png")

# ─────────────────────────────────────────────
# 7. SHAPLEY VALUES FOR ALL FEATURES → TOP 5
# ─────────────────────────────────────────────
print("\nCalculating Shapley values for all 7 features …")

def policy_proba(states_np):
    t = torch.FloatTensor(states_np)
    with torch.no_grad():
        return policy_net(t).numpy()

# Use a background summary of 200 samples to keep SHAP fast
bg   = shap.kmeans(test_states, 200)
explainer   = shap.KernelExplainer(policy_proba, bg)
sample_idx  = np.random.choice(len(test_states), 500, replace=False)
shap_vals   = explainer.shap_values(test_states[sample_idx], nsamples=100)

# shap_vals is list[2 actions] of (500, 7); take action=1 (inspect)
sv_inspect   = shap_vals[1]                          # shape (500, 7)
mean_abs_sv  = np.abs(sv_inspect).mean(axis=0)       # shape (7,)

importance   = sorted(zip(FEATURE_NAMES, mean_abs_sv), key=lambda x: x[1], reverse=True)
top5         = importance[:5]

print("\nShapley importance (all features, action=Inspect):")
for rank, (feat, val) in enumerate(importance, 1):
    marker = " ◀ top-5" if rank <= 5 else ""
    print(f"  {rank}. {feat:<22} {val:.4f}{marker}")

TOP5_NAMES  = [f for f, _ in top5]
TOP5_VALUES = [v for _, v in top5]

# Bar chart – all 7 features, sorted descending, top-2 highlighted
all_names  = [f for f, _ in importance]
all_values = [v for _, v in importance]
bar_colors = ['steelblue' if v >= sorted(all_values, reverse=True)[1] - 1e-6
              else 'lightsteelblue' for v in all_values]

fig, ax = plt.subplots(figsize=(9, 4))
bars = ax.bar(all_names, all_values, color=bar_colors, edgecolor='white', linewidth=0.8)
for bar, val in zip(bars, all_values):
    if val > 1e-4:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.0005,
                f'{val:.4f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
ax.set_ylabel('Mean |SHAP value| for Inspect action')
ax.set_xlabel('Feature')
ax.set_title('Feature Importance by Shapley Value — All 7 Features (REINFORCE Policy)')
ax.tick_params(axis='x', rotation=20)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('shap_top5.png', dpi=150)
plt.show()
print("Saved shap_top5.png")

# ─────────────────────────────────────────────
# 8. REWARD-WEIGHTING EXPERIMENTS → PARETO FRONTIER
# ─────────────────────────────────────────────
# Grid search over FN and FP penalty combinations.
# TP and TN rewards are held fixed. Each combination trains a fresh
# REINFORCE agent, yielding a cloud of (recall, retention, cost) points.
# We then compute the non-dominated (Pareto-optimal) subset and plot it.

# Log-space FN penalties: the policy's inspect/defer threshold shifts
# non-linearly with FN magnitude, so log-spacing gives better coverage
# of the transition region (the interesting part of the frontier).
fn_penalties = [-int(x) for x in np.logspace(np.log10(50), np.log10(12000), 16)]
fp_penalties = [-int(x) for x in np.logspace(np.log10(5),  np.log10(800),   8)]
TP_FIXED, TN_FIXED = 1000, 30

configs = [
    dict(tp=TP_FIXED, fp=fp, fn=fn, tn=TN_FIXED)
    for fn in fn_penalties
    for fp in fp_penalties
]   # 128 combinations

print(f"\nPareto grid search: {len(configs)} reward configurations …")

pareto_results = []
for i, scheme in enumerate(configs):
    print(f"  [{i+1:>2}/{len(configs)}] fn={scheme['fn']:>6}, fp={scheme['fp']:>5} …",
          end=' ', flush=True)
    tp_net = PolicyNet(STATE_DIM, ACTION_DIM)
    tp_val = ValueNet(STATE_DIM)
    tp_opt = optim.Adam(tp_net.parameters(), lr=1e-3)
    tv_opt = optim.Adam(tp_val.parameters(), lr=1e-3)

    for _ in range(3_000):
        idx    = random.randint(0, len(states_data) - 1)
        st     = torch.FloatTensor(states_data[idx])
        defect = int(defects_data[idx])
        probs  = tp_net(st)
        dist   = torch.distributions.Categorical(probs)
        act    = dist.sample()
        rwd    = compute_reward(act.item(), defect, r=scheme)
        val    = tp_val(st)
        adv    = rwd - val.item()
        pl     = -dist.log_prob(act) * adv
        vl     = mse_loss(val, torch.tensor([rwd], dtype=torch.float32))
        tp_opt.zero_grad(); pl.backward(); tp_opt.step()
        tv_opt.zero_grad(); vl.backward(); tv_opt.step()

    acts, rwds = evaluate(tp_net, test_states, test_defects, is_policy=True)
    tp_c, fp_c, tn_c, fn_c = cm(acts, test_defects)
    speed_val  = tp_c / (tp_c + fn_c) if (tp_c + fn_c) > 0 else 0
    retain_val = tn_c / (tn_c + fp_c) if (tn_c + fp_c) > 0 else 0
    cost_val   = -rwds.sum()

    pareto_results.append(dict(
        fn=scheme['fn'], fp=scheme['fp'],
        speed=speed_val, retention=retain_val, cost=cost_val
    ))
    print(f"recall={speed_val:.2f}, retention={retain_val:.2f}, cost=${cost_val:,.0f}")

# ── Compute non-dominated (Pareto-optimal) front ──
# Objectives: maximise recall, maximise retention, minimise cost.
# Convert to all-maximise: (recall, retention, -cost).
obj = np.array([[r['speed'], r['retention'], -r['cost']] for r in pareto_results])

def pareto_mask(obj_arr):
    """Return boolean mask; True where point is non-dominated."""
    n = len(obj_arr)
    dominated = np.zeros(n, dtype=bool)
    for i in range(n):
        for j in range(n):
            if i != j and not dominated[j]:
                if (np.all(obj_arr[j] >= obj_arr[i]) and
                        np.any(obj_arr[j] > obj_arr[i])):
                    dominated[i] = True
                    break
    return ~dominated

is_opt = pareto_mask(obj)
n_opt  = is_opt.sum()
print(f"\n{n_opt} Pareto-optimal policies identified out of {len(pareto_results)}.")

speeds     = np.array([r['speed']     for r in pareto_results])
retentions = np.array([r['retention'] for r in pareto_results])
costs      = np.array([r['cost']      for r in pareto_results])

# ── Plot: 3 pairwise projections ──
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

panel_defs = [
    # (ax, x-values, y-values, xlabel, ylabel, title, higher-x-better, higher-y-better)
    (axes[0], retentions, speeds,
     'Housing Unit Retention (Specificity)', 'Remediation Speed (Recall)',
     'Recall vs Retention', True, True),
    (axes[1], costs, speeds,
     'Cost (−total reward, lower=better)', 'Remediation Speed (Recall)',
     'Recall vs Cost', False, True),
    (axes[2], costs, retentions,
     'Cost (−total reward, lower=better)', 'Housing Unit Retention (Specificity)',
     'Retention vs Cost', False, True),
]

for ax, xs, ys, xlabel, ylabel, title, hx, hy in panel_defs:
    # All sampled policies (background cloud)
    ax.scatter(xs[~is_opt], ys[~is_opt],
               c='lightgray', s=50, zorder=2, label='Dominated')
    # Pareto-optimal points (no connecting line — with only 28 discrete
    # configs the step-wise front is not a smooth curve)
    ax.scatter(xs[is_opt], ys[is_opt],
               c='steelblue', s=120, edgecolors='navy', linewidths=0.8,
               zorder=4, label='Pareto-optimal')
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

fig.suptitle(
    'Pareto Frontier: Tradeoffs Between Remediation Speed, Cost, and Housing Unit Retention\n'
    f'({len(configs)} reward configurations; {n_opt} non-dominated)',
    fontsize=11, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.93])
plt.savefig('pareto_frontier.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved pareto_frontier.png")

# ─────────────────────────────────────────────
# 9. CONSOLE SUMMARY
# ─────────────────────────────────────────────
print("\n" + "═"*72)
print("PARETO-OPTIMAL POLICIES")
print("═"*72)
print(f"{'FN':>7} {'FP':>6} {'Recall':>7} {'Retain':>8} {'Cost':>16}")
print("─"*72)
opt_results = [pareto_results[i] for i in np.where(is_opt)[0]]
opt_results.sort(key=lambda r: r['speed'])
for r in opt_results:
    print(f"{r['fn']:>7} {r['fp']:>6} {r['speed']:>7.3f} {r['retention']:>8.3f} ${r['cost']:>14,.0f}")
print("═"*72)

print(f"\nTop features selected: {TOP5_NAMES}")
print("All plots saved: learning_curves.png, shap_top5.png, pareto_frontier.png")
