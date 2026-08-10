# Cartpole SOOPER Colab runner

Use a GPU runtime for full experiments. Keep `WANDB_API_KEY` in Colab's Secrets
panel (key icon); the runner reads it at runtime and never writes it to the
repository. Clone or upload the private research branch, then run:

```python
%cd /content/safe-learning
!python scripts/colab_cartpole_runner.py setup --repo-dir .
```

Restart the runtime if Colab had already imported JAX. Verify CUDA and access
to the official prior separately. Replace `YOUR_ENTITY` with the W&B entity in
which new experiment runs should be stored:

```python
%cd /content/safe-learning
!python scripts/colab_cartpole_runner.py verify \
  --repo-dir . \
  --prior-entity manuelwendl-eth-z-rich \
  --prior-id gaj7zb12
```

Run a short prior-free structural smoke test for all three methods:

```python
!python scripts/colab_cartpole_runner.py smoke \
  --repo-dir . \
  --results-dir /content/results/cartpole \
  --analysis-dir /content/results/analysis \
  --seeds 0
```

To test the actual prior path, add `--smoke-with-prior --entity YOUR_ENTITY`.
Run the matched full matrix (baseline, decomposed, oracle; seeds 0--4) with:

```python
!python scripts/colab_cartpole_runner.py full \
  --repo-dir . \
  --results-dir /content/results/cartpole \
  --entity YOUR_ENTITY \
  --prior-entity manuelwendl-eth-z-rich \
  --prior-id gaj7zb12 \
  --seeds 0,1,2,3,4
```

If the official artifact is inaccessible, first train the matched SPiDR prior:

```python
!python train_brax.py \
  +experiment=cartpole_swingup_sim_to_sim \
  training.seed=0 \
  wandb.entity=YOUR_ENTITY
```

Use its W&B run ID as `--prior-id NEW_RUN_ID --prior-entity YOUR_ENTITY` for
every method. This is a new matched experiment, not exact reuse of the paper's
prior.

Generate CSV tables and PNG/PDF plots after the runs:

```python
!python scripts/colab_cartpole_runner.py analyze \
  --repo-dir . \
  --results-dir /content/results/cartpole \
  --analysis-dir /content/results/analysis \
  --skip-login
```

To copy raw results to Drive, add both
`--mount-drive --drive-dir /content/drive/MyDrive/sooper-cartpole-results` to a
runner command. Copy `/content/results/analysis` as well if plots and tables
should be retained. Each phase records the baseline/research commit, exact
commands, JAX devices, and `pip freeze` under its results directory.
