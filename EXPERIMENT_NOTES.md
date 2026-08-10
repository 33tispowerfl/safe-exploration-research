# Cartpole SOOPER uncertainty-decomposition experiments

## Reproducibility contract

- Frozen LAS Group baseline commit:
  `76fa2f8f576e60a4417227793dd162f031ba89be`.
- Research branch: `uncertainty-decomposition`.
- The frozen commit is retained in Git history. Research variants are selected by
  configuration and reuse the original MBPO/SOOPER training path.
- The original Cartpole experiment file
  `ss2r/configs/experiment/cartpole_swingup_mbpo_sooper.yaml` is not changed.
- A run is a scientific comparison run only when all methods use the same prior
  checkpoint, seed, environment, network/optimizer configuration, horizon,
  budget, and evaluation configuration. Prior-free smoke tests are structural
  tests only and are never reported as experimental evidence.

## Cartpole prior `gaj7zb12`

The checkpoint ID was introduced by Manuel Wendl in commit `330d510`.
The repository hard-codes the W&B project as `ss2r`. W&B's public GraphQL API
reports Manuel Wendl's username as `manuelwendl` and default entity as
`manuelwendl-eth-z-rich`. Therefore the expected source is:

```text
entity:  manuelwendl-eth-z-rich
project: ss2r
artifact collection: checkpoint
artifact alias: gaj7zb12
```

Anonymous GraphQL lookup of `manuelwendl-eth-z-rich/ss2r` returned no visible
project on 2026-08-09; the other visible team candidate
`lvignola-eth-z-rich/ss2r` and `lasgroup/ss2r` were also invisible. This
machine has no W&B API key. The entity is therefore a strong provenance
inference from the introducing author's W&B default entity, not an
authenticated artifact-metadata confirmation. The artifact is not anonymously
accessible from the current environment. An authenticated user with project
access can verify and load it with:

```bash
wandb login
python scripts/verify_cartpole_prior.py \
  --entity=manuelwendl-eth-z-rich \
  --alias=gaj7zb12

python train_brax.py \
  +experiment=cartpole_swingup_mbpo_sooper_uncertainty_baseline \
  training.prior_wandb_entity=manuelwendl-eth-z-rich \
  wandb.entity=<YOUR_LOGGING_ENTITY>
```

The code resolves this as `ss2r/checkpoint:gaj7zb12` with the entity override.
The research utilities add an explicit read-only verification command; they do
not store API keys in this repository.

If access is denied after authentication, reproduce the prior with the frozen
code and the original SPiDR configuration:

```bash
python train_brax.py \
  +experiment=cartpole_swingup_sim_to_sim \
  training.seed=0 \
  wandb.entity=<YOUR_WANDB_ENTITY>
```

This composes `agent=sac`, `environment=cartpole_swingup`,
`agent/propagation=spidr`, and `agent/cost_robustness=ucb_cost`. It trains for
5,000,000 steps with action repeat 4, safety budget 100, 32 SPiDR perturbed
models, `propagation.lambda_=5e4`, and train/evaluation domain randomization.
At completion, `train_brax.py` uploads artifact collection `checkpoint` with
the new W&B run ID as its alias. Use that run ID for every compared method:

```bash
training.wandb_id=<NEW_RUN_ID> \
training.prior_wandb_entity=<YOUR_WANDB_ENTITY> \
wandb.entity=<YOUR_WANDB_ENTITY>
```

Using a newly trained prior is a new matched experiment, not an exact reuse of
the paper's `gaj7zb12` prior.

## Mathematical definition before implementation

Let the five learned dynamics models predict next observations
`s'_e in R^d`, rewards `r_e`, and costs `c_e`, for ensemble member
`e in {1,...,E}`. The frozen SOOPER scalar is retained exactly:

```text
sigma_j = population_std_e(s'_{e,j})
u_original = (1/d) sum_j sigma_j
```

The baseline uses `u_original` in both places:

```text
reward_tilde = mean_e(r_e) + optimism * u_original
cost_tilde   = mean_e(c_e) + pessimism * u_original
```

The proposed decomposition attributes the original scalar rather than
replacing it with an unrelated uncertainty score. For each sample, define the
centered ensemble state-prediction matrix `D in R^(E x d)`. Given a centered
safety score vector `v in R^E`, project ensemble variation onto the one-
dimensional ensemble direction associated with that safety score:

```text
D_structured = v (v^T D) / (v^T v + epsilon)
rho = ||D_structured||_F^2 / (||D||_F^2 + epsilon)
u_structured   = rho * u_original
u_unstructured = u_original - u_structured
```

Thus, up to the numerical epsilon,
`u_structured + u_unstructured = u_original`, and neither component invents a
new total uncertainty magnitude.

### Decomposed method

For the learned decomposition, `v` is the centered vector of the existing
ensemble cost-head predictions `c_e`. Therefore:

- **structured uncertainty** is the fraction of ensemble transition variation
  linearly explained by disagreement in predicted constraint cost;
- **unstructured uncertainty** is the residual ensemble transition variation
  orthogonal to cost-head disagreement.

No new model, labels, architecture, optimizer, or training pipeline is added.
The reward optimism remains `optimism * u_original`, isolating the experiment
to the safety treatment. The pessimistic cost bonus becomes
`pessimism * u_structured`; unstructured transition uncertainty is logged but
is not automatically treated as safety-relevant.

### Oracle method for Cartpole

The exact Cartpole constraint is `cost = 1[|x| >= 0.25]`, where the slider
position `x` is observation coordinate zero. The upstream MuJoCo Playground
observation is `[x, pole_cos, pole_sin, qvel...]`. The oracle uses the true
continuous signed constraint score for every ensemble next-state prediction:

```text
g(s'_e) = |s'_{e,0}| - 0.25
v_e = g(s'_e) - mean_k g(s'_k)
```

It then applies the same projection and attribution equations. This is an
oracle only with respect to known Cartpole constraint geometry; it does not use
future realized transitions, and it is not claimed to be available for an
unknown real-world constraint. Its optimistic reward treatment is identical
to baseline and decomposed, while its pessimistic bonus uses the oracle
structured component.

The learned and oracle decompositions can legitimately coincide when cost-head
variation is collinear with exact constraint-margin variation. Diagnostics
must distinguish identical uncertainty terms, identical margins, identical
actions, saturation far from the threshold, and cost-critic washout.

## Experimental matrix

Full experiments use seeds 0--4 and differ only in uncertainty selection:

| Method | Reward uncertainty | Cost uncertainty |
|---|---|---|
| baseline | `u_original` | `u_original` |
| decomposed | `u_original` | learned `u_structured` |
| oracle | `u_original` | oracle `u_structured` |

Smoke configurations use the same shortened settings for all methods. By
default they do not download a prior and therefore use an identically seeded
random frozen backup policy. Override the W&B fields to smoke-test the real
prior. Smoke results are never scientific results.

## Diagnostics and conservatism

Required training diagnostics are the original, learned structured,
unstructured, oracle structured, selected/effective reward and cost
uncertainties, optimistic and pessimistic bonuses, predicted reward/cost, and
relabelled reward/cost. The sampled cost-target diagnostic records the
unclipped target, previous target, selected target, clipping gap, and clipping
rate for the exact `min(new_target_q, old_target_q)` operation used by the
Cartpole cost critic. Evaluation diagnostics include prior cost Q, scaled prior
cost Q, cumulative cost, remaining budget, signed/minimum/absolute safety
margin, intervention, candidate/executed action moments and difference, policy
distance, episode reward, episode cost, and episode safety.

The analysis reports two transparent conservatism quantities rather than
claiming a formal optimality measure:

```text
intervention_rate = episode_interventions / episode_length
budget_slack = max(safety_budget - episode_cost, 0) / safety_budget
conservatism_index = intervention_rate * budget_slack
```

High `conservatism_index` means frequent fallback while leaving much of the
available episode budget unused. It is a diagnostic heuristic and must be
reported alongside return, safety, cost, intervention rate, and policy
distance.

## Assumptions and scientific concerns

1. The cost head is trained from the repository's recorded cost target. In the
   Cartpole wrapper that target is computed from the pre-step slider state,
   while the oracle score uses predicted next slider position. The one-step
   semantic difference is intentional to make the oracle forward-looking but
   must be acknowledged when interpreting learned-versus-oracle alignment.
2. Projection onto a scalar cost direction captures linear ensemble
   association only. Nonlinear or multimodal safety structure remains in the
   residual.
3. Removing residual uncertainty from the pessimistic cost bonus weakens the
   baseline safety heuristic; maintained empirical safety is a hypothesis, not
   a guarantee.
4. The oracle uses known simulator constraint geometry and is not a deployable
   method when that geometry is unavailable.
5. Hyperparameters are inherited from the frozen Cartpole SOOPER config and
   are not tuned per method.
6. Centering the oracle score removes the constant `0.25` threshold from the
   projection direction. The oracle attribution captures which ensemble
   variation changes exact constraint margin, while actual proximity to the
   boundary is handled downstream by the cost critic and safety margin. It is
   not a unique ground-truth factorization of epistemic uncertainty.
7. Episode action sums, squared sums, norms, and deltas are high-sensitivity
   action signatures, not a proof that every floating-point action in two runs
   is bitwise identical. Checkpoints remain available for a stricter trace
   comparison if the signatures diverge or an exact-action claim is required.
8. `PessimisticCostUpdate` can erase upstream uncertainty differences by
   selecting the old target. This is measured explicitly and must not be
   mistaken for evidence that the decompositions themselves are equivalent.

## Source changes

The merge commit `92e8317c43f5f6b2c46a7b06a4ccabd8bd7c2234`
brought frozen upstream into the research branch. The official baseline commit
and original Cartpole SOOPER experiment YAML remain intact. Research changes:

- `train_brax.py`: independently selects the read-only prior entity while
  preserving the original entity fallback.
- `ss2r/algorithms/mbpo/__init__.py`: passes uncertainty configuration and
  excludes prior-entity metadata from algorithm arguments.
- `ss2r/algorithms/mbpo/train.py`: passes the selector, creates sampled target
  diagnostics, and declares the expanded replay-buffer diagnostic schema.
- `ss2r/algorithms/mbpo/on_policy_training_step.py`: applies the configured
  cost uncertainty and logs model/bonus/target quantities.
- `ss2r/algorithms/mbpo/uncertainty.py`: contains the baseline-preserving
  formula and learned/oracle attribution.
- `ss2r/algorithms/mbpo/losses.py`: computes a read-only diagnostic of cost
  target min-clipping; loss and target calculations are unchanged.
- `ss2r/algorithms/mbpo/safety_filters.py`: adds signed/scaled margin and
  action diagnostics without changing the SOOPER intervention condition.
- `ss2r/algorithms/mbpo/data.py`: propagates current-action diagnostics before
  the evaluation wrapper aggregates them, avoiding the prior one-step lag.
- `ss2r/rl/evaluation.py`: aggregates the new per-episode diagnostics.
- `ss2r/configs/agent/mbpo.yaml` and
  `ss2r/configs/agent/uncertainty/{baseline,decomposed,oracle}.yaml`: add the
  configuration group; baseline is the default.
- Experiment configs `cartpole_swingup_mbpo_sooper_uncertainty_common.yaml`,
  `cartpole_swingup_mbpo_sooper_uncertainty_{baseline,decomposed,oracle}.yaml`,
  `cartpole_swingup_mbpo_sooper_uncertainty_smoke_common.yaml`, and
  `cartpole_swingup_mbpo_sooper_uncertainty_{baseline,decomposed,oracle}_smoke.yaml`:
  matched full and smoke matrices under `ss2r/configs/experiment/`. The
  original `cartpole_swingup_mbpo_sooper.yaml` is unmodified.
- `scripts/verify_cartpole_prior.py`: read-only artifact verification.
- `scripts/colab_cartpole_runner.py`, `scripts/requirements-colab.in`, and
  `scripts/requirements-colab.txt`: Colab setup, immutable Git revisions,
  Linux/CUDA lock, authentication, matched runs, provenance, and Drive copy.
  Brax is frozen at `aeda2a4269fa05fe17d3e678f15f11e7d01323a7`, Playground at
  `179d98010a8320b42048be53bddac6b678e842b8`; that Playground revision itself
  pins MuJoCo Menagerie at `14ceccf557cc47240202f2354d684eca58ff8de4`.
- `scripts/analyze_cartpole_uncertainty.py`: final/run-level CSVs, comparison
  plots, conservatism, and staged equality/washout indicators.
- `docs/COLAB_CARTPOLE.md`: Colab command sequence.
- `tests/test_mbpo_uncertainty.py`,
  `tests/test_cartpole_uncertainty_configs.py`, and
  `tests/test_policy_diagnostic_timing.py`: math, invariance, and logging-timing
  regression tests.
- `EXPERIMENT_NOTES.md`: this scientific/reproducibility record.

## Tests and observed results

Passed locally on macOS CPU with JAX/JAXLIB 0.4.34:

- `python -m compileall -q ss2r scripts tests`;
- `ruff check` and `ruff format --check` on changed Python paths;
- `git diff --check`;
- `PYTHONPATH=. pytest -q tests`: 12 passed, with two dependency deprecation
  warnings;
- focused uncertainty/config tests: 11 passed;
- `pip check`: no broken requirements;
- imports and device check: Brax 0.12.3, MuJoCo 3.3.0, JAX CPU device;
- Linux x86_64/Python 3.11/CUDA 12 lock regenerated with `uv pip compile` and
  exactly diffed against `scripts/requirements-colab.txt`;
- prior verifier without a key: expected exit 1, `UsageError: api_key not
  configured`; no anonymous access;
- all three prior-free 96-step smoke configurations completed for seed 0;
- analysis generated `per_run_final.csv`, `comparison.csv`,
  `paired_equivalence.csv`, PNG, and PDF from those smoke logs.

The smoke run is diagnostic only: it used an identically seeded random backup
policy, a 32-step episode, and no W&B prior. Final-step observations were:

| quantity | baseline | decomposed | oracle |
|---|---:|---:|---:|
| original disagreement | 0.127105 | 0.127105 | 0.127105 |
| effective cost uncertainty | 0.127105 | 0.0276857 | 0.0917722 |
| pessimistic cost bonus | 50.8419 | 11.0743 | 36.7089 |
| sampled unclipped cost target | 51.6359 | 11.8683 | 37.5029 |
| sampled target clipping rate | 1.0 | 1.0 | 1.0 |
| sampled selected cost target | 0.809600 | 0.809600 | 0.809600 |
| episode return | 0.000672356 | 0.000672356 | 0.000672356 |
| episode cost / safety | 0 / 1 | 0 / 1 | 0 / 1 |
| intervention rate | 0 | 0 | 0 |
| minimum safety margin | 99.7938 | 99.7938 | 99.7938 |

Thus the smoke uncertainties and bonuses were genuinely different, but target
min-clipping selected the same previous target and downstream behavior stayed
identical. This is evidence that the instrumentation detects a washout
mechanism, not evidence about full-horizon comparative performance.

Transient development failures, both resolved before final verification:

- config equivalence initially tried to resolve Hydra runtime-only names
  outside a Hydra job; the test now compares unresolved structure;
- the first smoke attempt found that the expanded live policy extras did not
  match the dummy replay schema. The schema was expanded, and a regression
  test also caught/fixed one-step-lagged evaluation diagnostics.

The isolated host Python was 3.11.1, below the repository's declared 3.11.6
minimum, so editable installation correctly refused; tests/runs used
`PYTHONPATH=.` in that isolated environment. Colab setup explicitly checks
Python >=3.11.6.

Not run: the 80,000-step x 5-seed GPU experiment matrix, any paper-result
claim, an authenticated `gaj7zb12` download, and SPiDR prior retraining. No GPU
result is fabricated.

## Unresolved issues

- Authenticated access to `gaj7zb12` requires a W&B account authorized for
  `manuelwendl-eth-z-rich/ss2r`; anonymous access is unavailable.
- The exact commit used to generate `gaj7zb12` and its resolved dependency lock
  are not embedded in the public repository metadata available anonymously.
  The Colab lock is an explicit current reconstruction of the frozen source's
  mutable dependency branches, not a claim that it equals the unpublished
  historical environment that generated the artifact.
- `manuelwendl-eth-z-rich/ss2r` is the best-supported entity/project pair, but
  only an authenticated successful verifier response can promote that
  inference to artifact-metadata confirmation.
- Full experiments remain to be executed on a CUDA/JAX GPU after authenticated
  prior access or matched SPiDR retraining.
