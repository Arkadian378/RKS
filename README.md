# RKS: Reinforced Kinematic Sheaves (prototype)

First code for the proposal *Kinematic Sheaves for the Coordination and Communication of Heterogeneous Robots
with Multi-Agent Reinforcement Learning* (`proposal_kinematic_sheaves (2).tex`). Section, proposition and table
numbers below refer to that file.

Status: sheaf library, kinematic models, unit tests, the quasi-static two-arm environment with hand-designed
controllers, and MAPPO with the communication layers (sheaf per robot and per body, CommNet, GAT, MPNN) plus the
sweep and analysis scripts for the 2x2 grid and the D1-D8 screening. The experiments themselves are not run yet.

## Layout

```
rks/
  lie.py            SE(3) algebra in NumPy (Lynch & Park: V = (w, v), W = (m, f), Ad_T = [[R,0],[[p]R,R]])
  torch_lie.py      the same, batched in PyTorch
  sheaf.py          cellular sheaves: coboundary, Laplacian, H^0/H^1, Euclidean and normalized diffusion,
                    packet loss, Kron reduction
  mechanism.py      mechanisms and velocity sheaves, locked sheaf, brakes and lost actuators, rho_O,
                    both graph granularities of D1 (per body, per robot)
  robots.py         UR5 (standard DH) and Franka Panda (modified DH): FK, spatial screws, space Jacobian
  torch_robots.py   batched FK / Jacobian, damped least squares
  envs/quasistatic.py   TwoArmTransport: vectorized quasi-static environment
  control/oracle.py     centralized oracle and decentralized expert (with and without sheaf communication)
  marl/comm.py          communication layers (all send 6 numbers per agent per round)
  marl/policy.py        decentralized actors (structured or MLP), centralized critic, parameter sharing (D7)
  marl/mappo.py         MAPPO, gradient through the communication layer, residual penalty, message loss
tests/              97 tests (pytest), about 30 s on 4 CPU cores
scripts/expert_grid.py  hand-designed controllers on the 2x2 grid (frames x calibration)
scripts/train.py        one training run; every config field is a command-line flag (--help)
scripts/sweep.py        the planned sweeps: --plan grid (2x2 x 7 methods) or --plan screen (D1-D8, one at a time)
scripts/analyze.py      IQM over seeds with 95% bootstrap CIs, steps to 70% success, xi recovery error
experiments/preregistration.md  thresholds to fix (dated) before the main sweeps
results/expert_grid.md  output of expert_grid.py
```

## Install and run

```
pip install numpy torch pytest
python -m pytest -q tests
python scripts/expert_grid.py --envs 512 --seeds 3 --out results/expert_grid.md
```

Training:

```
python scripts/train.py --comm sheaf --residual const --frames random --calib-rot-deg 5 --calib-trans 0.01 \
    --steps 20000000 --seed 0 --out runs/try/s0
python scripts/sweep.py --plan grid --seeds 5 --steps 20000000 --jobs 4      # resumable
python scripts/analyze.py runs/grid --out runs/grid/summary.md
```

`--device cuda` moves the networks to the GPU; the environment runs on `--device` of the env group
(`--device cuda` sets the env, `--train-device cuda` the networks).

## What the tests check

* Lemmas 3.1-3.3, Def. 8.1 (Ad of T exp(xi) is a rigid motion), torch and NumPy agree.
* Props. 3.5-3.7 (Euler characteristic, diffusion as projection with rate, residual in H^1), 6.3 (object
  elimination, also through the Kron reduction), 6.4 (mean-square bound with packet loss, Monte Carlo),
  5.4 (tolerance criterion, on both arms), 7.1 (exact transport), 7.2 (gauge equivariance, see below).
* Table 1 (all rows, 5 random seeds), Table 2 (all rows), the locked-sheaf statements after Table 2, Table 4
  (UR5 wrist singularity).
* Environment: zero internal force at reset even with calibration error, rigid motion of the closed chain
  produces no internal force, frame covariance of the observations, the oracle solves the task, and the
  calibration error hurts the sheaf with nominal maps but not with the true maps.

## Trial training runs

`results/trial_runs/`: one seed, 5M steps, sheaf vs no communication. Smoke level only, see the note there.

## Findings while writing the code

1. **Table 2, 7 + 6 row.** It matches braking the 7-joint arm. Braking the 6-joint arm gives
   (6, 5) and (5, 4): the object loses mobility. The proposal should say which arm is braked.
2. **Table 4.** Linear decrease of sigma_min and the jump to (1, 1) at q5 = 0 are confirmed, but the absolute
   values depend on the other joint angles, which the proposal does not give. At the UR5 home configuration
   (0, -1.2, 1.6, -1.97, q5, 0) the values are 6.2e-2, 3.6e-2, 1.25e-2, 3.8e-3, 1.26e-3.
3. **Gauge equivariance (Prop. 7.2) needs orthogonal frame changes.** Ad_T is not orthogonal when the
   translation is non-zero, so a frame change of a robot base (rotation + translation) does change the limit
   of the Euclidean diffusion, and so does a change of length unit. The *normalized* diffusion
   x <- x - alpha D^{-1} L x (D = block diagonal of L) commutes with any invertible change of frame; with invertible
   maps it is the edge-space update x_i <- x_i - alpha P_i^{-1}(P_i x_i - y_mean) and with the object eliminated one
   round gives the exact mean of Prop. 6.3. If the object node is kept explicit it must be initialized at the mean
   of the proposals (or eliminated), otherwise the consensus is shrunk towards its initial value.

## Environment: TwoArmTransport

UR5 (6R) and Panda (7R) hold the two ends of a 40 cm bar with an established rigid grasp; the task is to bring
the bar to a goal pose (up to 15 cm and 20 deg away). Actions are joint velocities. Each grasp is a stiff 6-D
spring (100 N m/rad, 10^4 N/m); the object sits at the equilibrium of the two springs and the springs carry the
internal wrench, the self-equilibrated force of H^1 of the locked sheaf. The episode fails above 50 N or 2 N m.

Options that map to the experiments: `frames` = shared | local (each agent observes in its own, randomly placed,
base frame), `calib_rot_deg` / `calib_trans` (grasp calibration error unknown to the agents, `calib_mode` fixed or
per episode), vision noise on the object pose, wrist force/torque sensing. Each agent's observation also comes
with what the communication layer needs: its Jacobian, link poses and the object pose through the nominal grasp,
all in its own frame. About 15k environment steps per second on 4 CPU cores.

## First results (hand-designed controllers, no learning)

`results/expert_grid.md`, 3 seeds x 512 environments. Main points:

* The centralized oracle succeeds 99.9% of the time with a peak internal force of 1.6 N: the environment is solvable.
* Without communication each arm plans from its own noisy view of the object: 98% success but 27 N peak
  internal force (limit 50 N).
* The sheaf with correct maps (one round, normalized diffusion) brings the peak force to 5 N with 99.8% success.
* With a 5 deg / 1 cm grasp calibration error and nominal maps, success drops to 58% (± 21% across seeds, depending
  on the direction of the offset) and the peak force rises to 39 N. With the true maps, which is what a perfectly
  learned residual xi would give, success returns to 99.8%. **A wrong prior is worse than no communication**,
  which is exactly the gap the learned residual has to close (ablation A2 vs the full method).
* Euclidean diffusion with K = 2 rounds doubles the peak force compared with one round of normalized diffusion
  (10.8 N vs 5.3 N in shared frames, 12.2 N vs 5.4 N in random frames: the Euclidean convergence rate depends on
  the frames); it needs about 8 rounds to catch up. Relevant for D4 and for bandwidth.
* Shared vs random frames makes no difference for these controllers, as expected: they use the maps and are
  equivariant by construction. The H2 effect has to come from learned communication without that structure.

## MARL: methods and options

All methods with communication send one 6-number message per agent per round, for K rounds (`--rounds`).
The GAT and the MPNN also receive, for free, the relative pose of the two agents' frames as an edge feature
(computed from the grasp-based object pose estimates): this favours the baselines.

| `--comm` | What it is | Proposal |
|---|---|---|
| `none` | no communication | lower bound |
| `commnet` | mean of the neighbours' messages, fixed scalar weights | CommNet / GCN class |
| `gat` | one attention layer per round; scores see the edge features, messages are not transformed | GAT / TarMAC class |
| `mpnn` | message function MLP(message, edge features) | strongest baseline |
| `sheaf` | one node per robot, object eliminated on each robot (D1 = robot, D8 = on each robot) | Section 8.2 |
| `sheaf_body` | one node per link + object node; joints are local edges, grasps are interface edges (D1 = body) | Section 4 |

Sheaf options: `--maps prior|learned|orthogonal` (prior = Ad of the grasp transform with residual, learned = free
6x6 maps, A1; orthogonal = maps in SO(6), A10), `--residual none|const|mlp` (none = prior only, A2),
`--diffusion normalized|euclid`, `--rounds K`, `--alpha`, `--learn-joints true` (per body: learned joint screws
and stiffnesses, D2), `--lambda-xi`, `--lambda-energy` (D5), `--drop` / `--eval-drop` (message loss).
Policy options: `--actor structured|mlp` (structured: mean = J^+ x the communicated twist, or the joint-velocity
prior read from the per-body sheaf, plus a small MLP correction), `--sharing per_agent|shared` (D7, shared is
conditioned on a morphology descriptor). Not implemented yet: HAPPO and off-policy SAC (D6), ADMM (D4), warm
start across steps (A8).

The residual follows Def. 8.1: T~_{O,ee} = T_{O,ee} exp(xi). The environment's calibration error is defined the
same way, so the ideal residual is xi_i = eps_i and `analyze.py` reports the recovery error.

Environment frames for H2: `--frames shared` (world frame, random object orientation), `--frames random` (each
agent gets an independent random frame every episode: same distribution of its own observations as `shared`, but
messages are not comparable without transport), `--frames local` (each agent's base frame; the relative pose of
the bases is fixed by the closed chain, so it changes little between episodes and is not a good H2 condition).

Reward: progress towards the goal, a small internal-force cost, success bonus, and a failure penalty larger than
the internal-force cost of a whole episode (otherwise PPO learns to end episodes early, which happened in the
first trials).
