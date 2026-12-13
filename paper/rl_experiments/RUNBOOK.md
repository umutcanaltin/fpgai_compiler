# Workstation runbook — native paper campaigns

**State:** Code for source-only planning, explicit L0 smoke, independent replay and strict qualification gating is committed. The maintainer reported 757 passing CPU tests on the preceding source revision. **No new licensed Vitis HLS campaign has been launched by ChatGPT.** All native commands below run only on the workstation where the user types them.

## Scientific boundaries

- The initial executable method is `graph_actor_critic`, the only source-registered policy at the start of this sprint. PPO/A2C/REINFORCE/SAC are not yet native-audited and must not be included in paper data until implementations and algorithm-aware audits are tested.
- Native study directories are create-only; never relabel, modify or merge historical results.
- L0–L6 each require at least 100 **complete** online training tasks with exactly 10 original Vitis evaluations per training episode for a full study; independent heldout controls require additional original calls.
- Rewards come only from strict original source-attested numerical, resource, CSim and Vitis CSynth timing qualifications. These are HLS estimates, **not** measured chip latency or post-route Fmax.
- Smoke is **not** learning evidence. The 22-call L0 smoke engineering gate is exactly 22 cases, independent source replay passed, at least 14 strictly qualified, and zero timing parse exceptions. Any failure stops progression automatically.
- The paper launcher requires smoke and full run to use the **same stage, agent, seed and Git commit**; do not change source between smoke and full. Fresh output roots always.

## 1. Refresh code and preflight

```bash
cd ~/Desktop/github_projects/fpgai_research
git pull --ff-only origin main
export PYTHONPATH="$PWD/src:$PWD"
python -m pip install --no-deps -e .
python -m rl_environment.runtime_contract
python -m compileall -q src rl_environment tests
python -m pytest -q
git status --short
command -v vitis_hls
```

Do not proceed if source binding, tests, clean-worktree verification, or Vitis executable availability fail. The launcher repeats the clean Git/source checks.

## 2. Source-only first campaign plan (zero vendor calls)

```bash
python -m rl_environment.paper_campaign --stage L0 --mode smoke --seed 111
python -m rl_environment.paper_campaign --stage L0 --mode full --seed 111
```

Neither command creates a native study. Do not confuse `paper_comparison.py`'s 21 planned stage/seed experiments with actual runs.

## 3. First original-Vitis L0 smoke — intentional foreground execution

The following command **actually invokes up to 22 licensed Vitis HLS evaluations**. Only run after verifying that your PC is ready, and do not choose a previously created output directory.

```bash
python -m rl_environment.paper_campaign \
  --stage L0 --agent graph_actor_critic --mode smoke --seed 111 \
  --execute-native --max-total-vitis-calls 22 \
  --output build/paper_rl/l0_graph_actor_critic_seed111_smoke_v1 \
  --vitis-executable vitis_hls
```

On completion, the launcher independently replays and audits the original cases, runs the read-only qualification funnel, and prints `smoke_gate.status`. **Do not run full training unless it is `SMOKE_ACCEPTED_FOR_FULL_RESEARCH`.**

If the process fails or is interrupted, keep the original directory untouched and use a new version suffix for a subsequent attempt. Preserve terminal logs and native case directories.

## 4. Full L0 — separate explicit decision and 1,090-call maximum

Only after passing the **same-commit** original smoke:

```bash
python -m rl_environment.paper_campaign \
  --stage L0 --agent graph_actor_critic --mode full --seed 111 \
  --execute-native --max-total-vitis-calls 1090 \
  --smoke-study build/paper_rl/l0_graph_actor_critic_seed111_smoke_v1 \
  --output build/paper_rl/l0_graph_actor_critic_seed111_full_v1 \
  --vitis-executable vitis_hls
```

The launcher refuses an incomplete, mismatched or poorly qualified smoke and automatically performs read-only independent audit/funnel on the completed full campaign. A completed run still is not a proof of DRL learning or a physically validated FPGA clock.

## 5. Evidence exports, only after complete audit

```bash
python -m rl_environment.paper_evidence \
  --study build/paper_rl/l0_graph_actor_critic_seed111_full_v1 \
  --output build/paper_rl/l0_graph_actor_critic_seed111_paper_v1

python -m rl_environment.gym_curriculum_report \
  --study L0=build/paper_rl/l0_graph_actor_critic_seed111_full_v1 \
  --output build/paper_rl/l0_graph_actor_critic_seed111_scorecard_v1
```

Report qualified and unqualified outcomes, no-feasible-test cases, separate matched heldout results, costs and honest uncertainty; do not combine incompatible raw latency across network shapes. Do not run more stages or seeds automatically: each needs its own original 22-call audited smoke gate, 100×10+ independently audited campaign, and sufficient disk/runtime budget.

## 6. Follow-up algorithm development

The prospective `agents/candidates/` specifications are **not** executable DRL agents. Each new policy must implement and test the complete agent protocol, checkpointing, source code registry, scientific diagnostics, and **algorithm-aware independent audit** before launching its own source-immutable smoke. The existing audit includes checks specific to the graph actor-critic diagnostic loss and one update per original call; register no algorithm without adjusting/independently testing those invariants. Do not bypass the auditor by pretending a different algorithm uses the old update rule.

The paper matrix and publication method requirements live in [README](README.md) and [EXPERIMENT_MATRIX](EXPERIMENT_MATRIX.md). Use fresh source-bound output paths; no experimental result belongs in Git unless redacted and approved for release.


## Staged workstation execution (2026-12-10)

After clean source qualification and create-only paper setup, inspect the next exact registered stage and tool paths:

```bash
python -m rl_environment.experiments.hardware_paper_campaign --root "$ROOT" --launch-info
```

This runs no vendor program, does not verify licences or versions, and does not authorize any native calls. Check source coverage blockers, free space and all remaining tool paths. For comprehensive setup supply both original trained model directories, explicit target contract and --external-hls4ml; --frequency is included. For base setup use --frequency explicitly. No omitted study is silently treated as completed.

Execute exactly ONE stage by copying the reported next_stage.id and its max_hls_calls and max_vivado_calls (including explicit zero):

```bash
python -m rl_environment.experiments.hardware_paper_campaign --root "$ROOT" \
  --run-next STAGE_ID --authorize-hls-max HLS_MAX --authorize-vivado-max VIVADO_MAX
```

The same journal and lock as --run-block/--run-all are used. You may switch between staged and block execution at completed stage boundaries. A full stage still needs the entire smoke block, sufficient remaining combined storage, and original runner audits. Missing tool paths are refused before that stage's journal allocation. An interrupted stage blocks new work; use existing explicit job/episode-boundary recovery and then zero-call --reconcile-stage. Never retry a partial native case. Once all stages have journal receipts, use --collect-verified FRESH_OUTPUT for independent result replay and native accounting. No GitHub Actions.


For the first workstation integration gate, use `bash scripts/run_hardware_rl_local_qualification.sh "$ROOT" --frequency` (or all comprehensive setup flags). It records the checked-out revision, environment diagnostics, gate log, available plan summaries and exit status in a private timestamped diagnostic tar.gz in your home directory even if the gate fails. No native case data or model files are collected. Do not start smoke unless source qualification completes. Whole-block launches now check all their required executable paths before allocating any stage; whole-paper launch checks future tools before the first smoke. This is path discovery only, not a licence/version check.

The opt-in example target `examples/hardware_rl_targets/k26.json` uses published AMD DS987 nominal PL capacity and the original eight-unit search limit. It enables the distinct Zynq-7020 to Kria K26 transfer study without guessing a target capacity. Validate actual tool/part availability with the independent target smoke. This is not a board-level capacity reservation or cross-vendor experiment.


### Compact native HLS retention (fresh source revision only)

New native cases retain original source, invocation receipts, logs, synthesis reports, CSim reports/results, and Verilog/VHDL/ROM paths. Disposable project work files move into a private same-volume quarantine; only after identical independent replay and retained hash verification does cleanup publish hardware_retention.json and delete quarantine. Failed native processes stay full. The direct native API supports retention="full" for debugging. An interrupted retention transaction must be inspected without rerunning the original call; quarantine may contain the only copy of removed paths until receipt publication. Do not edit or compact an existing pinned campaign. Start a fresh qualified study and measure actual retained storage, including metadata and failed cases; capacity admission remains mandatory. Cleanup does not reduce native invocation counts or guarantee a particular storage saving.


If a fresh compact-retention run is interrupted during cleanup, stop the original process before inspecting it. The standalone `python -m rl_environment.infrastructure.hardware_retention --case EXACT_CASE_DIRECTORY --recover` explicitly restores uncommitted quarantined paths, or verifies a committed receipt and finishes quarantine removal. It never authorizes Vitis or restarts an episode. Campaign-level recovery remains subject to existing immutable completed-episode rules. Later independent audits verify compact-retention hashes and the original audit digest.


### Live episodic learning diagnostics

All trainable main campaign policies update only after complete audited episodes. Actor-critic uses one-step detached TD targets, REINFORCE and PPO use discounted Monte Carlo returns; macro PPO and family transfer use one native terminal reward for a source trajectory. Per-step rewards and episode returns are already persisted in trials.jsonl and episodes.jsonl (macro: episode_*/trial.json). Step progress and reward contracts are printed into the original stage logs. Do not equate loss with reward or combine different objectives/seeds.

Run the read-only monitor in a second terminal from the repository:

```bash
python -m rl_environment.experiments.hardware_training_monitor \
  --root "$ROOT" --output "$HOME/fpgai-rl-dashboard" --watch 15
```

Open the output index.html in your browser. The dashboard automatically follows the most recently active training job, or replace --root with --job EXACT_TRAINING_JOB_ROOT to pin a specific job. CSV outputs are derived and refreshed; the immutable journals are the source of truth. Ctrl+C stops only the monitor. Incomplete episodes show step rewards, not completed episode returns. Timing axes use original invocation timestamps/durations when available. It is not independent hardware qualification and never launches native tools. Use fresh source-pinned campaign registration for the changed actor-critic update semantics; do not rerun or overwrite previous cases.

The monitor also preserves each discovered job's separate derived CSV/HTML under the dashboard directory's jobs/ folder; the index follows the latest active job and links to individual job curves. It retries transient read errors in watch mode without replacing the last valid snapshot. No combined reward curve across algorithms or objectives is produced.

### Long paper protocol (1000 episodes)

Pass `--long-training` to the fresh local qualification wrapper or full experiment planner. Each main learned treatment and seed receives 1000 episodes x 10 native calls (10,000 calls/job), with fresh initial-state digest verified on replay. The 100-graph default training catalog is visited in ten seeded permutations. Short plans remain pilots; smoke and supplemental macro/family budgets are unchanged. Explicit native segments and capacity gates still apply. The frequency plan inherits the long-training flag. Full and frequency reports now export `paper_episode_rewards.csv`, `paper_episode_anytime.csv`, and `paper_episode_blocks.csv` (100-episode blocks). Each row is derived from complete audited jobs; partial study exports are labeled incomplete. First best observed call is retrospective, not proven optimality or a stopping rule. Existing matched heldout search-efficiency target tables remain the primary comparison. A live dashboard is optional.

For a long main training job paused at a completed episode boundary, use `python -m rl_environment.experiments.hardware_episode_export --plan-file FULL_PLAN --job JOB_ID --output FRESH_EXPORT_DIRECTORY`. This independently audits the closed prefix, requires compact retention for each original case and exports paper tables and a hashed manifest. A prefix is provisional, never a complete paper claim. Full native run admission requires accepted same-regime main smoke and exact segment calls. Keep failed native evidence and old pinned experiments unchanged. The main standalone experiment runner can execute a main study without starting separately registered macro or physical supplements.

### First standalone long main-study launch

After activating the local virtual environment and sourcing the AMD tools, run `bash scripts/run_hardware_rl_long_main_local.sh FRESH_ROOT 100 1160`. This is explicit authorization for the 160-call main search-clock smoke plus 100 PPO episodes (1000 native calls). It performs source qualification first, registers a separate fresh five-seed 1000-episode main study with all learned treatments and matched controls, requires the native smoke gate, and exports audited paper tables into the diagnostic ZIP. It does not launch macro, family, transfer, frequency or physical supplements, and is not the combined paper runner. Continue the same source-pinned job only with `hardware_experiment --plan-file FULL_PLAN --resume-job s111_ppo_train --stop-after-episodes 100 --authorize-calls 1000` at an audited closed boundary, adjusting exact calls for the final segment. All other jobs need explicit authorization. A failed stage stops and preserves original evidence; no automatic retry. Keep the prior campaign and source revision intact.

Verified numerical rejection is a valid negative native observation in fresh studies only: the original complete CSim receipt must prove finite error exceeding the registered tolerance with positive failures and complete sample/output coverage, and original E3, cycles, resources and timing must still be independently attested. No positive latency for numerical failure; missing/ambiguous evidence still stops. Keep b866c71 evidence immutable and use fresh registration for the changed reward-admission contract.
