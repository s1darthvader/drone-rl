# Model-Based and Model-Free Deep RL for UAV Window Traversal

**An empirical study of MC-PILCO, TD3, and MBPO on a randomised PyBullet quadrotor benchmark (`gym_pybullet_drones`)**

> **Repository Note:** This repository serves as a complete technical report and visual/trajectory archive of the study. Original training scripts are omitted; all figures, trajectory visualisations, architectural details, and empirical findings are documented below alongside saved trajectory artifacts in `trajectories/`.

---

## Abstract

We benchmark three deep reinforcement learning paradigms on a 3D quadrotor window-traversal task in `gym_pybullet_drones`:
1. **MC-PILCO** — a stochastic, model-based policy search method using probabilistic dynamics ensembles and differentiable particle rollouts.
2. **TD3** — a model-free, off-policy actor-critic baseline.
3. **MBPO** — a Dyna-style hybrid agent combining an ensemble world model with a TD3 actor-critic trained on mixed real and synthetic transitions.

All three agents share an identical task formulation: the same 18-dimensional observation space, reward structure, randomised window centre, yaw randomisation ($\psi \in [-\pi/4, \pi/4]$), window-size sweep ($w \in \{0.7, 0.5, 0.3, 0.1\}\text{ m}$), and normalised position-set-point action interface built atop an inner PID controller.

* **MC-PILCO** achieves **100% deterministic evaluation success across every tested window size**—down to $0.1\text{ m}$, narrower than the Crazyflie's rotor-tip span—within **11–14 outer iterations** (**4,250–4,750 real environment steps**).
* **TD3**, trained with roughly two orders of magnitude more real interaction ($\sim 1 \times 10^6$ steps per window), peaks at **68%** ($0.7\text{ m}$), **30%** ($0.5\text{ m}$), **24%** ($0.3\text{ m}$), and **10%** ($0.1\text{ m}$).
* **MBPO** reaches **75%** on the $0.7\text{ m}$ opening after **~70,000 real steps** (narrowly beating TD3 on the wide setting), but collapses to **0%** on the $0.5\text{ m}$ opening after **~75,000 steps**, illustrating the sharp boundary where ensemble model bias overwhelms narrow geometric tolerances.
* Under per-step Gaussian sensor noise $\xi \sim \mathcal{N}(0, \sigma^2 I)$ injected during both training and evaluation, **MC-PILCO preserves 100% success up to $\sigma = 0.10$** (~10 cm $1\sigma$ position error) before degrading to **22%** at $\sigma = 0.30$.

---

## Table of Contents

1. [Task & Environment Formulation](#1-task--environment-formulation)
2. [Algorithms & Implementation Details](#2-algorithms--implementation-details)
3. [Empirical Results](#3-empirical-results)
4. [Diagnostics & Mechanistic Analysis](#4-diagnostics--mechanistic-analysis)
5. [Limitations & Future Work](#5-limitations--future-work)
6. [Repository Structure & Trajectory Artifacts](#6-repository-structure--trajectory-artifacts)
7. [References](#7-references)

---

## 1. Task & Environment Formulation

### 1.1 Physical Setup
The environment is built on `CtrlAviary` from `gym_pybullet_drones` simulating a single **Crazyflie 2.X (CF2X)** quadrotor at **240 Hz** physics integration (control at **48 Hz** for MC-PILCO and **30 Hz** for TD3). Inside the workspace, a vertical wall is procedurally constructed from four box collision primitives framing a square/rectangular opening.

<p align="center">
  <img src="assets/task_setup.png" alt="Window-traversal task schematic and PyBullet rollout" width="90%">
  <br>
  <em>Figure 1: (a) Six representative episodes overlaid on a randomly yawed wall and opening. (b) Live PyBullet rollout of a trained policy traversing the rectangular aperture.</em>
</p>

Per episode, the environment randomises:
* **Window centre** $c \in \mathbb{R}^3$
* **Window opening width** $w \in \{0.7, 0.5, 0.3, 0.1\}\text{ m}$
* **Wall yaw orientation** $\psi \in [-\pi/4, \pi/4]$

Episodes terminate upon successful window traversal, contact with the wall, or episode timeout. The reward combines a smooth progress signal toward the window centre with a discrete traversal bonus and a discrete collision penalty.

### 1.2 Observation Space
Every agent observes an 18-dimensional state vector:

$$o_t = \begin{bmatrix} p_t, & v_t, & \eta_t, & \omega_t, & c - p_t, & \hat{n} \end{bmatrix} \in \mathbb{R}^{18}$$

* $p_t \in \mathbb{R}^3$: world-frame position
* $v_t \in \mathbb{R}^3$: linear velocity
* $\eta_t \in \mathbb{R}^3$: roll-pitch-yaw Euler angles
* $\omega_t \in \mathbb{R}^3$: body-frame angular velocity
* $c - p_t \in \mathbb{R}^3$: relative vector to the window centre
* $\hat{n} \in \mathbb{R}^3$: unit normal vector of the wall plane

Including $c - p_t$ and $\hat{n}$ makes the task Markovian and fully observable, allowing MC-PILCO's imagined rollouts to reconstruct wall geometry analytically rather than forcing the dynamics network to memorise static obstacle coordinates.

### 1.3 Hierarchical Action Interface (PID Inner Loop)
The 4-dimensional policy output $a_t \in [-1, 1]^4$ decomposes into a unit direction vector and a squashed relative step magnitude:

$$\hat{d}_t = \frac{a_{1:3}}{\Vert{}a_{1:3}\Vert{}_2} \in S^2, \qquad m_t = \left(\frac{a_4 + 1}{2}\right)^2 \in [0, 1]$$

Squaring $(a_4 + 1)/2$ biases exploration toward smaller, smoother set-point increments inside the linear operating regime of the inner controller. Both terms are scaled by $\Delta_{\max}$—empirically calibrated as the maximum single-step offset `DSLPIDControl` can track without attitude excursions ($\Delta_{\max} = 0.15\text{ m}$ at 48 Hz with 6 action repeats for MC-PILCO; $\Delta_{\max} = 0.081\text{ m}$ at 30 Hz with 2 action repeats for TD3):

$$p_t^* = p_t + m_t \Delta_{\max} \hat{d}_t \xrightarrow{\text{DSLPIDControl}} \text{Motor RPMs}$$

> **Design Lesson — Why Not Direct Rotor RPMs?**
> Exposing the four motor RPM commands directly to the policy caused both model-free and model-based agents to diverge within a handful of episodes. Because rotor thrusts are tightly coupled around the body axes, mild exploration noise induces attitude excursions an order of magnitude faster than policy gradients can stabilise, causing immediate yaw spin or floor crashes and flat-lining the value function on the crash penalty. Closing the inner attitude loop with `DSLPIDControl` isolates the outer geometric navigation problem.

---

## 2. Algorithms & Implementation Details

### 2.1 MC-PILCO (Stochastic Model-Based Policy Search)
Our MC-PILCO implementation combines four core components to backpropagate policy gradients directly through stochastic imagined trajectories:

<p align="center">
  <img src="assets/mcpilco_architecture.png" alt="MC-PILCO data flow" width="85%">
  <br>
  <em>Figure 2: MC-PILCO loop. Real transitions train a probabilistic ensemble (orange) and seed particle-based differentiable rollouts (teal), allowing direct gradient ascent on imagined return.</em>
</p>

1. **Probabilistic Dynamics Ensemble:** $E = 7$ neural networks $\{f_{\theta_e}\}_{e=1}^7$ ($3 \times 256$ MLP with SiLU activations) predict diagonal Gaussian state deltas $\Delta s' \sim \mathcal{N}(\mu_{\theta_e}(s, a), \operatorname{diag}(\sigma_{\theta_e}^2(s, a)))$ using a clamped log-variance head ($\log \sigma^2 \in [-5.0, 1.0]$). Each network is trained for 50 NLL epochs on a bootstrap resample of the replay buffer, and the $K = 5$ elite models with lowest validation loss are retained.
2. **Particle-Based Rollouts with Common Random Numbers (CRN):** At each policy update, 128 start states are sampled from the buffer, replicated into $P = 64$ particles, and rolled forward for horizon $H$ ($H = 5 \to 6$). A single noise tensor $\xi \sim \mathcal{N}(0, I)^{H \times P \times B \times d_s}$ is drawn once at the start of the rollout and reused across updates to reduce Monte-Carlo gradient variance.
3. **Welford Delta Normalisation:** Running mean and standard deviation normalise both input states and target deltas so high-magnitude angular velocities ($\sim \text{rad/s}$) do not drown out millimetre-scale position deltas ($\sim \text{mm/step}$).
4. **Differentiable Analytic Geometry & Return:** Because dynamics, reparameterised sampling, and analytic plane-crossing geometry are differentiable in PyTorch, imagined return $J(\phi) = \mathbb{E}[\sum_t r_t(s_t, \pi_\phi(o_t))]$ is maximised directly via Adam with gradient clipping at $1.0$ and an EMA action smoother ($\alpha = 0.8$).

```python
class DynamicsModel(nn.Module):
    def __init__(self, state_dim, action_dim, hidden=256, logvar_min=-5.0, logvar_max=1.0):
        super().__init__()
        self.logvar_min, self.logvar_max = logvar_min, logvar_max
        self.trunk = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
        )
        self.mu_head = nn.Linear(hidden, state_dim)
        self.lv_head = nn.Linear(hidden, state_dim)

    def forward(self, state, action):
        h = self.trunk(torch.cat([state, action], dim=-1))
        mu = self.mu_head(h)
        lv = torch.clamp(self.lv_head(h), self.logvar_min, self.logvar_max)
        return mu, lv
```

```python
# Core differentiable imagined rollout with Common Random Numbers (CRN)
noise = torch.randn(horizon, particles, B, state_dim, device=device)

for t in range(horizon):
    flat_obs = obs.reshape(-1, obs_dim)
    action = policy(flat_obs)
    if prev_action is not None:
        action = alpha * prev_action + (1 - alpha) * action
    prev_action = action

    phys = flat_obs[:, :state_dim]
    norm_phys = (phys - obs_mean) / obs_std
    model = ensemble[random.choice(elite)]
    mu, lv = model(norm_phys, action)

    eps = noise[t].reshape(-1, state_dim)
    norm_dlt = mu + eps * torch.exp(0.5 * lv)
    delta = norm_dlt * delta_std + delta_mean
    next_phys = phys + delta
    # Analytic window-plane intersection & differentiable reward accumulation...
```

### 2.2 TD3 (Model-Free Baseline)
* **Architecture:** Deterministic actor $\pi_\phi: \mathbb{R}^{18} \to [-1, 1]^4$ and twin critics $Q_{\theta_1}, Q_{\theta_2}$ using $512 \to 512 \to 256$ MLPs ($\sim 4.05 \times 10^5$ actor parameters—$5.7\times$ larger than MC-PILCO's $7.17 \times 10^4$-parameter policy).
* **Training Regime:** 20 parallel environments, replay buffer size $10^6$, batch size 1024, $\gamma = 0.99$, $\tau = 0.005$, target smoothing noise $0.2$ clipped at $0.5$, policy delay $d = 2$, exploration noise annealed $0.25 \to 0.03$ over 30 outer iterations, trained up to $\sim 10^6$ environment steps per window size.

### 2.3 MBPO (Dyna-Style Hybrid)
* **Architecture & Buffer:** Pairs the exact $E=7 / K=5$-elite SiLU probabilistic ensemble from MC-PILCO with a capacity-matched TD3 actor-critic ($4.05 \times 10^5$ actor parameters; 19-D observation including a rollout-step indicator).
* **Training Regime:** Collects 20 real episodes per outer iteration, refits the ensemble for 50 NLL epochs, unrolls $H = 4$-step synthetic branches from real states, and trains TD3 for 400 gradient steps per iteration on a **1:4 real-to-synthetic minibatch ratio** over 75 outer iterations ($\sim 75,000$ real steps).

---

## 3. Empirical Results

### 3.1 Headline Comparison Across Window Sizes

All evaluations are computed over **50 deterministic rollouts** per checkpoint on randomised window centres and wall yaws ($\psi \in [-\pi/4, \pi/4]$):

| Algorithm | Family | Window $w$ [m] | Best Eval Success | Real Env Steps to Best | Convergence / Training Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **MC-PILCO** | Model-Based | 0.7 | **100%** | **4,500** | Reaches 100% by outer iter. 12 |
| **MC-PILCO** | Model-Based | 0.5 | **100%** | **4,500** | Reaches 100% by outer iter. 12 |
| **MC-PILCO** | Model-Based | 0.3 | **100%** | **4,750** | Reaches 100% by outer iter. 13 |
| **MC-PILCO** | Model-Based | 0.1 | **100%** | **4,250** | Reaches 100% by outer iter. 11 |
| **TD3** | Model-Free | 0.7 | 68% | ~25,000 | Best at iter. 13 of 23 (~1M total budget) |
| **TD3** | Model-Free | 0.5 | 30% | 13,000 | Best at iter. 6 of 13; high variance |
| **TD3** | Model-Free | 0.3 | 24% | ~18,000 | Best at iter. 9 of 12 |
| **TD3** | Model-Free | 0.1 | 10% | 28,000 | Best at iter. 15 of 17 |
| **MBPO** | Hybrid | 0.7 | 75% | ~70,000 | Peaks at iter. 70 of 75 (~75k total budget) |
| **MBPO** | Hybrid | 0.5 | 0% | ~75,000 | Zero successful rollouts across 75 iters |

### 3.2 MC-PILCO Window-Size Ablation & Sample Efficiency
Across all four window widths ($0.7\text{ m}$ down to $0.1\text{ m}$), MC-PILCO escapes the negative crash-reward floor within 10 outer iterations and hits 100% deterministic evaluation success by iteration 14—before TD3 even finishes its initial warm-up phase.

<p align="center">
  <img src="assets/mcpilco_learning.png" alt="MC-PILCO learning curves" width="90%">
  <br>
  <em>Figure 3: MC-PILCO training return (left) and 50-episode deterministic evaluation success rate (right) across all four window sizes.</em>
</p>

<p align="center">
  <img src="assets/ablation_heatmap.png" alt="MC-PILCO ablation heatmap" width="85%">
  <br>
  <em>Figure 4: Evaluation success rate surface across window sizes and outer iterations (forward-filled past early stopping).</em>
</p>

### 3.3 Head-to-Head & Pareto Frontier Analysis
While TD3 degrades monotonically as the geometric aperture narrows ($68\% \to 30\% \to 24\% \to 10\%$) and exhibits high return variance due to frequent wall collisions, MC-PILCO occupies the top-left corner of the cost-accuracy Pareto frontier across every window width. MBPO surpasses TD3 on the wide $0.7\text{ m}$ opening ($75\%$ vs. $68\%$) at an order-of-magnitude higher data budget than MC-PILCO, but fails completely ($0\%$) when the opening shrinks to $0.5\text{ m}$.

<p align="center">
  <img src="assets/head_to_head.png" alt="MC-PILCO vs TD3 comparison" width="90%">
  <br>
  <em>Figure 5: Best evaluation success rate (left) and success vs. cumulative real environment steps on a log scale (right) for MC-PILCO and TD3.</em>
</p>

<p align="center">
  <img src="assets/pareto_efficiency.png" alt="Sample efficiency Pareto frontier" width="90%">
  <br>
  <em>Figure 6: Sample-efficiency Pareto plots comparing best success rate against (a) real steps to best checkpoint and (b) total real environment budget consumed.</em>
</p>

### 3.4 Robustness to Sensor Noise
To evaluate sensitivity to onboard state-estimation noise, i.i.d. Gaussian noise $\xi \sim \mathcal{N}(0, \sigma^2 I)$ was injected into the observation vector at every step during both training and evaluation at $w = 0.7\text{ m}$:

* **$\sigma \in \{0.00, 0.01, 0.03, 0.10\}$:** **100% best evaluation success** (at $\sigma = 0.10$, the $1\sigma$ position error is ~10 cm—roughly the Crazyflie's full rotor-tip span). Trajectory plots confirm closed-loop real-time reaction to noisy position estimates rather than open-loop memorisation.
* **$\sigma = 0.30$:** Drops to **22%** once $1\sigma$ position uncertainty approaches half the window width.

<p align="center">
  <img src="assets/noise_ablation.png" alt="MC-PILCO sensor noise ablation" width="90%">
  <br>
  <em>Figure 7: MC-PILCO evaluation curves (left) and peak success rates (right) under per-step Gaussian observation noise.</em>
</p>

<p align="center">
  <img src="assets/noisy_trajectories.png" alt="Noisy closed-loop trajectories at sigma=0.10" width="90%">
  <br>
  <em>Figure 8: Closed-loop MC-PILCO rollouts under &sigma; = 0.10 observation noise; trajectories jitter in response to sensor perturbations while still threading the opening cleanly.</em>
</p>

### 3.5 Traversal Quality & Normalisation Diagnostics
By iteration 14, converged MC-PILCO policies reduce mean episode crossing time from **~55–68 steps down to ~45 steps** and sharpen lateral aim error at the wall plane from **4–6 cm down to 1.5–3 cm**. Running-normaliser statistics collected over 83,200 transitions confirm why per-dimension delta normalisation is essential: angular-velocity deltas exhibit roughly $10^3\times$ larger variance than position deltas.

<p align="center">
  <img src="assets/solution_quality.png" alt="Time to crossing and aim accuracy" width="90%">
  <br>
  <em>Figure 9: Mean episode duration (left) and lateral centre-of-mass error at the window plane (right) across MC-PILCO iterations.</em>
</p>

<p align="center">
  <img src="assets/normalizer_stats.png" alt="Running normaliser statistics" width="90%">
  <br>
  <em>Figure 10: Welford running-normaliser mean &plusmn; 1&sigma; for the 12-D physical state (left) and one-step state deltas (right).</em>
</p>

---

## 4. Diagnostics & Mechanistic Analysis

### 4.1 Three-Way Policy Vector Fields & Critic Value Landscapes
Sweeping the deterministic actors across an $(x, y)$ grid at $z = 1.0\text{ m}$ (zero velocity, yawed wall) exposes why the three algorithms diverge:

* **MC-PILCO** learns a smooth, yaw-covariant vector field across the entire upstream half-plane that funnels states directly into the opening at near-saturated magnitude, decelerating immediately downstream.
* **TD3** collapses to an almost direction-agnostic, saturated unit-magnitude field ("fly fast forward") because wall collisions create an early Q-function sink: crashing terminates the episode early and stops accruing small progress penalties, trapping deterministic exploration.
* **MBPO** exhibits a classic **"critic-ahead-of-actor"** regime: reconstructing $V^\pi(s) = Q_{\theta_1}(s, \pi_\phi(s))$ from the saved twin critic reveals that the critic accurately localises the wall plane and high-value crossing funnel, while the delayed-update actor only commits to strong commands close to the opening.

<p align="center">
  <img src="assets/policy_fields_3way.png" alt="Three-way policy vector field comparison" width="95%">
  <br>
  <em>Figure 11: Top-down commanded direction (arrows) and thrust magnitude (colour) at z = 1 m for a 15&deg;-yawed wall across MC-PILCO, TD3, and MBPO (upstream half-plane is in-distribution).</em>
</p>

<p align="center">
  <img src="assets/mbpo_value_map.png" alt="MBPO reconstructed state-value heatmap" width="75%">
  <br>
  <em>Figure 12: Reconstructed MBPO state-value landscape V<sup>&pi;</sup>(s) = Q<sub>&theta;<sub>1</sub></sub>(s, &pi;<sub>&phi;</sub>(s)), showing a sharp value kink across the green opening.</em>
</p>

<p align="center">
  <img src="assets/trajectories_3way.png" alt="Sample successful trajectories across all three algorithms" width="95%">
  <br>
  <em>Figure 13: Representative successful traversals for MC-PILCO (left), TD3 (centre), and MBPO (right).</em>
</p>

### 4.2 Why Differentiable Rollouts Beat Dyna-Style Rollouts on Tight Apertures
1. **Analytic Geometry Inside Imagination:** Reading $c$ and $\hat{n}$ directly from $o_t$ gives MC-PILCO exact wall-plane coordinates inside imagined rollouts, whereas MBPO relies on noisy synthetic transitions to teach a critic where the wall lies.
2. **Soft Collision Boundaries via Particle Ensembles:** Averaging across $P = 64$ stochastic particles smooths the discrete binary wall-collision indicator into a continuous gradient $\partial r / \partial \phi$, letting failed imagined rollouts push the policy back toward the opening.
3. **Success-Manifold Width vs. Model Error:** At $w = 0.7\text{ m}$ ($35\text{ cm}$ half-width), centimetre-scale ensemble prediction errors stay inside the valid traversal corridor, so MBPO's 1:4 real-to-synthetic buffer densifies genuine successes ($75\%$). At $w = 0.5\text{ m}$, lateral ensemble error flips imagined traversals into real crashes and produces "hallucinated successes" that misguide the Q-function ($0\%$).

<p align="center">
  <img src="assets/actor_architectures.png" alt="Actor parameter counts and layer norms" width="90%">
  <br>
  <em>Figure 14: (a) Actor parameter counts (MC-PILCO uses 71,684 parameters vs. ~405,000 for TD3 and MBPO). (b) Per-layer &ell;<sub>2</sub> weight norms.</em>
</p>

---

## 5. Limitations & Future Work

* **Analytic vs. Contact-Based Collision Checks:** MC-PILCO evaluates wall intersections via signed-plane geometry inside imagined rollouts rather than PyBullet mesh contacts; the $w = 0.1\text{ m}$ result demonstrates centre-of-mass tracking precision rather than physical clearance for a ~9 cm rotor-span airframe.
* **Synthetic Sensor Noise:** Observation noise ablations use i.i.d. Gaussian noise rather than correlated drift or IMU bias; future evaluations should test realistic state-estimator drift models.
* **Seed Coverage & Controller Coupling:** Headline window sweeps use a single fixed random seed (`seed = 42`), and $\Delta_{\max}$ is calibrated specifically to `DSLPIDControl`. Extending comparisons to value-equivalent world models (e.g., TD-MPC2), multi-seed confidence intervals, and physical Crazyflie hardware transfer are natural next steps.

---

## 6. Repository Structure & Trajectory Artifacts

```text
.
├── README.md                  # Complete technical report, methodology, and results
├── assets/                    # Figures exported from the study (learning curves, policy fields, value maps)
└── trajectories/              # Saved rollout trajectory data (including additional trajectories beyond the slides)
```

*(Note: Document the specific filenames, array/CSV column conventions—e.g., `[t, x, y, z, vx, vy, vz, roll, pitch, yaw, wx, wy, wz, action, outcome]`—and window/noise configurations stored inside `trajectories/`.)*

---

## 7. References

1. **Deisenroth & Rasmussen (2011).** *PILCO: A model-based and data-efficient approach to policy search.* ICML.
2. **Lillicrap et al. (2016).** *Continuous control with deep reinforcement learning.* ICLR.
3. **Fujimoto, van Hoof, & Meger (2018).** *Addressing function approximation error in actor-critic methods.* ICML.
4. **Chua et al. (2018).** *Deep reinforcement learning in a handful of trials using probabilistic dynamics models (PETS).* NeurIPS.
5. **Janner et al. (2019).** *When to trust your model: model-based policy optimization (MBPO).* NeurIPS.
6. **Amadio et al. (2022).** *Model-based policy search using Monte Carlo gradient estimation with real systems application (MC-PILCO).* IEEE Transactions on Robotics, 38(6), 3879–3898.
7. **Panerati et al. (2021).** *Learning to fly—a gym environment with PyBullet physics for reinforcement learning of multi-agent quadcopter control.* IEEE/RSJ IROS.
