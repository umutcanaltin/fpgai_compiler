# Hardware RL experiment execution gate (HW-RL-12)

New source requires workstation verification. No source-only success is
native HLS evidence. Do not start a full experiment before complete
focused/full tests and original native smoke audits. No automatic resume.

## CPU and source acceptance

    python -m pip install -e '.[rl,onnx,test]'
    python -m compileall -q rl_environment tests examples
    python -m pytest -q tests/test_rl_hardware*.py tests/test_rl_full_hardware_space.py tests/test_rl_installed_cli_packaging.py
    python -m pytest -q
    python -m examples.make_hw_rl_scenario_demo build/hw12_smoke_inputs --seed 111 --clock-ns 32
    fpgai-rl-hardware-experiment --tasks build/hw12_smoke_inputs/tasks.json --root build/hw12_smoke_native --plan-file build/hw12_smoke_plan.json

This produces a create-only source-pinned 40-call plan (12 training,
28 validation; test reserved). It actually validates compiler source,
sample geometry, Gym observations and legal action preview for every
task, without Vitis. Default clock is fixed by the manifest; 32 ns is an
easier *requested HLS target*, not verified feasible hardware timing.
Default reward dense_latency is an explicit new treatment, not a change
to the historical default in hardware_campaign.

## Opt-in one-job native launch

After inspecting the plan and checking disk and Vitis environment:

    fpgai-rl-hardware-experiment --plan-file build/hw12_smoke_plan.json --run-job s111_ppo_train --authorize-calls 4
    fpgai-rl-hardware-experiment --plan-file build/hw12_smoke_plan.json --audit-job s111_ppo_train
    fpgai-rl-hardware-experiment --plan-file build/hw12_smoke_plan.json --run-job s111_ppo_validation --authorize-calls 4

Do the other IDs from the printed plan with their own exact call budget.
Each run independently audits its required dependencies and its result.
No native call can be started by planning, reporting or audit. Preserve
partial roots and diagnose incomplete cases rather than overwriting them.

## Full protocol

Use a genuinely structure-disjoint manifest with at least 100 distinct
training graphs and >=10 distinct graphs each for validation/test; each
split includes both supported operator families. Three or more seeds,
10 calls per episode, all tasks covered, optional PPO representation
ablations. Inspect the exact total and available storage before explicitly
authorizing individual jobs. Use matched stochastic frozen evaluation
including a never-trained GNN, classical within-task search and random.
Do not use the test split to select reward/architecture hyperparameters.
A full experiment is still HLS-estimated latency only; routed timing and
board measurements require separate evidence.
