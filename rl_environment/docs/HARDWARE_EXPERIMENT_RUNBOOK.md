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

## Larger deterministic source benchmark (HW-RL-13)

    python -m examples.make_hw_rl_benchmark_catalog build/hw13_catalog --seed 111 --clock-ns 32
    fpgai-rl-hardware-experiment --tasks build/hw13_catalog/tasks.json --root build/hw13_full_native --plan-file build/hw13_full_plan.json --profile full

The generated catalog has 100 training, 20 validation and 20 test graph
structures, balanced between dense and convolutional families. These are
small synthetic ONNX fixtures, not trained application models; include
externally sourced trained-model tasks in a separate registered study if
required. Do not execute full jobs before independent smoke audits, disk
budget, and source qualification review. The default full plan has
17,400 native evaluations (9,000 training, 4,200 validation, 4,200 test).
Optional PPO ablations increase this total.

    fpgai-rl-hardware-report --plan-file build/hw12_smoke_plan.json --output build/hw12_smoke_report

Reports only include independently complete audited jobs; absent/failed
jobs are explicit. Use a fresh output directory for each report.

## Controlled episode segments and continuation (HW-RL-14)

Example: the four-call PPO smoke training job may be run in two segments.

    fpgai-rl-hardware-experiment --plan-file build/hw12_smoke_plan.json --run-job s111_ppo_train --stop-after-episodes 1 --authorize-calls 2
    fpgai-rl-hardware-experiment --plan-file build/hw12_smoke_plan.json --resume-job s111_ppo_train --authorize-calls 2

Use the exact original plan and source, not a new output directory. Resume only after an independently audited completed prefix, with no orphaned native attempts. A crash inside an episode remains provisional and requires diagnosis; never delete case directories or silently repeat calls. A segment that ends before the full campaign has no completed summary and cannot satisfy experiment dependencies.

## Optional extended classical controls (HW-RL-15)

Add `--extended-controls` to both smoke and full plan creation to include GP-UCB, local Parzen density search and elite proposal-context mutation. These are source-local sequential controls and not a claim of global architecture-space search. The default 40-call smoke remains available; extended smoke costs 104 calls (four calls per episode) and extended full costs 21,000 (no representation ablations). Inspect the exact preregistered budget.

## Required full-study acceptance (HW-RL-16)

    fpgai-rl-hardware-experiment --plan-file build/hw12_smoke_plan.json --acceptance

After this returns AUDITED_SMOKE_ACCEPTED, create a full plan using the same clock, reward, ablation and control flags as the smoke plan, plus:

    fpgai-rl-hardware-experiment --tasks build/hw13_catalog/tasks.json --root build/hw13_full_native --plan-file build/hw13_full_plan_accepted.json --profile full --smoke-plan build/hw12_smoke_plan.json

Full job launch without the pinned accepted smoke is blocked. The installed Vitis path/version is checked before authorized full execution, and a storage floor is calculated from the largest actual smoke case. Retain the original case files, and use small authorized segments when disk capacity permits. Extended smoke requires four native calls per episode; e.g. one two-episode PPO training job needs eight calls, not four.

## Workstation acceptance and one foreground smoke command (HW-RL-17)

    python -m pip install -e '.[rl,onnx,test]'
    bash scripts/run_hardware_rl_source_gate.sh build/hw17_smoke
    python -m rl_environment.experiments.hardware_experiment --plan-file build/hw17_smoke_plan.json --status

Only after successful CPU/source acceptance and checking the local Vitis setup and available disk, authorize the complete default smoke:

    python -m rl_environment.experiments.hardware_experiment --plan-file build/hw17_smoke_plan.json --run-smoke --authorize-calls 40

For extended controls, use a fresh prefix with --extended-controls; the planned budget is 104 calls (without representation ablations). Status lists the fresh-job remaining budget. A partially executed job must be independently inspected and explicitly resumed at a valid completed boundary before bulk smoke continues. Full launch remains per-job with pinned smoke acceptance.

## Fresh-policy and structural-holdout gate (HW-RL-18)

The source gate now exercises all selected methods and GNN ablations on real compiler-derived observations, including heldout source-only graph loading. No optimizer update or native evidence is produced. Checkpoints created by new native campaigns include original training structural fingerprints and replay checks expected optimizer update counts; old campaigns must be audited with their pinned original source.

## Source package and continuation gate (HW-RL-19)

The source acceptance command also needs g++ (host-float verification). It generates temporary original HLS packages for each unique fresh policy proposal and verifies the initial generated host model against the NumPy reference. Temporary source package checks and reference ranges never certify fixed-point CSim or timing. The resume integration test is explicitly CPU-fixture-only; native resume must still be verified by real smoke evidence.

## Paper analysis endpoints (HW-RL-20)

`fpgai-rl-hardware-report` now exports `paired_budget_trials.csv`, `matched_budget_curves.csv`, and `native_costs_by_treatment.csv` in addition to earlier outputs. The two preregistered primary test contrasts are PPO against random and untrained GNN, not the most favorable post-hoc pair. The final-budget feasibility-first win score retains infeasible cases; the conditional geometric ratio is not an all-case speedup. Crossed bootstrap intervals require at least five seeds and ten graphs and are exploratory, not simultaneous or confirmatory. Three-seed plans remain descriptive; explicitly add --seed 111 --seed 222 --seed 333 --seed 444 --seed 555 for a five-seed full plan if the budget permits. Training costs are reported separately from the identical heldout evaluation budget. No fabricated point values for missing or infeasible graphs.

## Topology-diverse paper benchmark (HW-RL-21)

    python -m examples.make_hw_rl_benchmark_catalog build/hw21_diverse_catalog --topology-diverse --seed 111 --clock-ns 32

This produces the same 100/20/20 graph counts and nominal native call budgets, now covering eight ordered topology skeletons and eight reference inputs per graph. Exactly half the default heldout test tasks use reserved parallel dense or residual convolution skeletons. Source-only descriptors appear in catalog_description.json; plan creation independently derives and pins the graph/topology fingerprints and heldout strata. Run the normal full source preflight and smoke gate before any native execution. Report heldout_strata.csv separately from the primary all-test-graph endpoints. These are synthetic architectures, not trained-model accuracy benchmarks; no claim of generalization to arbitrary ONNX or unseen operator families.

## Prospective PPO learning curves (HW-RL-22)

Add `--learning-curve` to a new **full** experiment plan. It freezes the intermediate 25/50/75% training checkpoints before inspecting validation outcomes, requires completed training, and evaluates each on the same validation graphs and per-episode call budget as the final PPO and untrained GNN. This adds 600 calls per seed for the default cohort. Only final PPO is evaluated on test. Report `validation_learning_curve.csv` against completed training calls per seed; `native_costs_by_treatment.csv` includes the intermediate validation cost. These are exploratory validation curves; never pick a checkpoint using them within the registered study.

## Test isolation and runtime pinning (HW-RL-23)

Before the first test job, independently audit every registered training and validation job across all seeds. The native campaign now records Python, NumPy, ONNX, Gymnasium and PyTorch package versions, machine architecture and CPU thread/deterministic settings, plus exact initial and frozen policy tensor hashes. Keep those runtime settings fixed for native run, resume, and later independent audit. The PPO/untrained comparison refuses mismatched initial tensors. These checks do not establish that optimizer updates reproduce across differing CPUs or software builds.

## Literature-inspired informed baseline and Pareto outputs (HW-RL-24)

Add --bottleneck-control to both smoke and full plans if desired. Base smoke becomes 44 calls; with extended controls and representation ablations it becomes 144 calls (8 × (5 training + 13 validation jobs)). Use the exact plan budget, not an estimate. Full adds 400 calls per seed at default 20/20 heldout tasks. The method is a lightweight pressure-guided coordinate heuristic, not AutoDSE. Report pareto_frontiers.csv and paired_pareto_coverage.csv as secondary descriptive evidence; the primary objective remains constrained qualified HLS-estimated latency.

## Private trained-model supplement and related work (HW-RL-25)

Read [RELATED_WORK_AND_EVIDENCE.md](RELATED_WORK_AND_EVIDENCE.md). Discover original private trained assets with the existing MNIST asset locator. After identifying original MLP and CNN directories, append them to a new full catalog (never publish weights):

    python -m examples.append_hw_rl_trained_mnist --base-manifest build/hw25_diverse/tasks.json --mlp-directory /path/to/original/mlp --cnn-directory /path/to/original/cnn --output build/hw25_application --samples-per-task 8

Use build/hw25_application/tasks.json in a fresh full plan. The exact plan budget increases by 20 calls per evaluation method per seed for two extra test graphs at ten calls each. Primary endpoints use base-catalog tasks only; the two trained models are secondary workloads with a small deterministic numerical CSim cohort, not a native full-set classification accuracy result. If asset checks or source preflight fail, preserve and report the blocker; do not substitute synthetic networks or use historical native results. Same-source smoke is still mandatory.

## Compiler contract observation ablation (HW-RL-26)

Add --contract-ablation to both fresh smoke and full plans. PPO without compiler contract features masks only the added tensor lifetime and lowered tiling columns, while keeping operator type features, mapping requests and graph message passing. Source-stage ordinals are not cycles or physical memory allocation. Default full budget increases by 1,400 native calls per seed at 100/20/20 graphs; base smoke by 8 calls (extended smoke by 16). Inspect exact plan budget. No native calls during preparation. Workstation validation pending.

## Foreground training phases (HW-RL-27)

After the exact same-source smoke has been audited and a fresh full plan has passed source preflight, inspect --status for fresh_native_calls_by_phase. Run each phase separately with its explicit remaining integer budget:

    fpgai-rl-hardware-experiment --plan-file build/full_plan.json --status
    fpgai-rl-hardware-experiment --plan-file build/full_plan.json --run-phase train --authorize-calls <EXACT_FRESH_TRAIN_CALLS>

Only after complete independent audit of training, use --run-phase validation, then after all development audits --run-phase test. Every launch is foreground, no implicit retries, and an interrupted job must be audited/resumed individually. Completed phases never silently rerun. The reported fresh-call budget excludes incomplete roots; it does not authorize them. No native calls by status or planning.

## Complete prospective study setup (HW-RL-28)

Run from the repository root after installing the editable research dependencies. The following create-only setup does not invoke Vitis or train any algorithm:

    python -m rl_environment.experiments.hardware_paper_setup --root build/paper_v28

By default this preregisters five seeds, both fixed and learned clock studies, all controls and representation ablations, intermediate PPO checkpoints, topology-diverse 100/20/20 base graphs and separate six-graph smoke. Add both --mlp-directory and --cnn-directory to include the original private application models as secondary heldout cases. No silent substitution. Source-preflight JSON receipts, source/runtime identity, exact per-phase budgets and hashes are persisted in setup.json. Both studies remain separate; no claim of statistically independent cohorts across clock regimes. If any gate fails, retain the incomplete root and fix the source before preparing a fresh root. The full plans already pin their smoke plans; actual audited smoke is still mandatory. No source receipt implies native feasibility.

## Paper gate, capacity and publication bundle (HW-RL-29)

Install editable dependencies including the optional paper extra. The complete foreground source gate is `bash scripts/run_hardware_rl_paper_gate.sh build/FRESH_PAPER_ROOT`. It runs CPU tests, compiler binding checks, both prospective study preparations and source-only setup revalidation. It never authorizes Vitis. `python -m rl_environment.experiments.hardware_paper_setup --root build/FRESH_PAPER_ROOT --status` checks original plan/receipt hashes and, only after successful native smoke, computes descriptive serial vendor time and storage projections from actual smoke cases. It does not estimate absent observations or claim that the full catalog has the same cost as smoke.

After an entire full study independently completes, `fpgai-rl-hardware-publication --plan-file build/FRESH_PAPER_ROOT/fixed/full_plan.json --output build/FRESH_PUBLICATION` creates a fresh independently audited report, source-pinned figure inputs, vector PDF/SVG primary test budget curves, optional validation checkpoint curves, native cost figure and hashed manifest. Separate fixed/search reports; no combined independent-replicate claim. Undefined conditional latency remains missing, and incomplete studies cannot produce publication figures. No post-route measurements implied.

## Separate reference and physical follow-up (HW-RL-30)

Full plans preregister one unchanged default-architecture HLS reference per test task, separate from learning/search budgets. Also preregister one base-test graph per operator-family/seen-unseen-topology cell, selected lexicographically before training, lowest registered seed, random/untrained GNN/PPO. After all full jobs independently pass audit, `python -m rl_environment.experiments.hardware_followup --plan-file PATH --root NEW_ROOT --prepare` selects lowest qualified HLS latency then earliest trial; missing qualification/RTL means no replacement. It stages original RTL and ROMs in separate fresh paths. `--run-reference-task ID --authorize-calls 1` or `--run-physical-case ID --authorize-calls 1` authorize exactly one vendor invocation; `--audit` independently checks receipts without vendor tools. Strict stable ROM, clean DRC OOC routing is separate from HLS and board measurements. No same-period physical speed claim for differing learned clock targets. Unknown URAM remains unknown. External-tool and device-transfer experiments require separate matched protocols; not implied.

## Paired clock comparison (HW-RL-31)

When both registered fixed and learned-clock studies fully complete, `python -m rl_environment.experiments.hardware_clock_comparison --root build/PAPER_ROOT --output build/NEW_CLOCK_COMPARISON` independently audits the original full studies and exports a matched secondary comparison on the same base tasks, seeds and per-episode budget. It requires identical original Vitis identity. No fabricated values or independent-sample interpretation; training and search clock conditions change together. GitHub Actions must not be used by owner request. No native launch from the comparison.

## Zero-shot target-device study (HW-RL-32)

Before either original smoke or full study starts, optionally register a separate transfer for each clock regime using `python -m rl_environment.experiments.hardware_device_transfer --prepare --root NEW_ROOT --source-plan FULL_PLAN --target-json TARGET_CONTRACT.json`. The JSON must specify exactly part, resource_caps (LUT/FF/DSP/BRAM18K/URAM) and max_parallel_units; these are explicit research limits, not inferred device capacity. Source/target ONNX and samples, numerical tolerance, clock setup, seed/task order and test call budget are identical. Target smoke is an independent infrastructure qualification on the source smoke graphs; its learned weights are never transferred. After all source jobs and target smoke have independently audited, run individual frozen transfer jobs with exact `--run-job ID --authorize-calls N`. `--report NEW_REPORT_ROOT` requires all original transfer cases audited and computes PPO vs random/untrained GNN on target base-test tasks. No target training updates in transfer evaluation. The source GNN observes resource limits, not a device embedding; this studies same-backend FPGA retargeting, not cross-vendor transfer. No local execution yet.

## Original hls4ml default comparator and integrated optional studies (HW-RL-33)

The paper setup accepts --transfer-target-json and --external-hls4ml, registering and preflighting supplements before native work and pinning their manifests and budgets in setup.json. The latter requires the existing comparison and reference extras (hls4ml 1.3.0 and ONNX Runtime). The external study uses all registered dense base test graphs, exact unchanged ONNX and samples, default nominal 16/6 precision and RF1, one Vitis CSim+CSynth call per supported project. It is a real hls4ml compiler baseline, not a reproduction of AutoDSE/HAQ or an external optimizer. No CNN layout assumption; unsupported conversion/staging remains visible, no replacement. Prepared project and test data hashes, native logs, output matrix and whole-top XML are checked; original part, 27%-rounded uncertainty, timing, five resource limits and numerical tolerance must match to qualify estimated latency. Explicit one-shot native execution only after complete original source audit; first PPO trial comparison is descriptive and retains missing/failed outcomes. Not a matched full-budget external search, bit-exact arithmetic, physical speedup or statistical superiority claim. No tool called by implementation or plan creation. Original external conversion/native integration still requires qualification.

Transfer reports additionally compare source versus target on the same method/seed/task/budget cells and show the descriptive change in PPO's advantage over each matched control. External source receipts are rechecked against registered converter configuration and C++ source hashes; incomplete attempted runs are retained as unaudited, never as measured infeasibility. Setup status exposes supplementary study inventories. Isolated CPU checks are not complete integration or licensed-tool qualification.

## Budget-matched original hls4ml grid (HW-RL-34)

Unified --external-hls4ml now prepares a ten-point deterministic original hls4ml grid on every registered dense fixed-clock base-test graph: nominal precision 16/6 and 12/6, each with reuse factors 1, 2, 4, 8, 16. The first point is the unchanged default comparator, so no separate duplicate reference launch. This is our fixed-grid baseline using the real hls4ml compiler, NOT AutoDSE/HAQ or an external optimizer reproduction. Individual --run-case IDs use TASK__slot_00 through TASK__slot_09, each with exact --authorize-calls 1. Direct --prepare without --grid remains one-shot. Source conversion failure, duplicate generated firmware, failed/unaudited native invocation or mismatched/incomplete reports are explicit noncomparable slots, not measured infeasibility and never replaced. A complete matched prefix requires one distinct, original audited CSim+CSynth observation per slot with matching part, clock, uncertainty, all five resource counts and bounded latency; numeric/resource/timing gate rejection can be an audited infeasible point. The report retains every registered task/seed/budget cell, with full-cohort win score only if every cell has a complete matched prefix. Shared deterministic external grid across seed cells is descriptive, not independent replications. No training or native calls by setup.

## Source episode viability and matched initialization (HW-RL-35)

Every source preflight now establishes one deterministic architecture-only path of the full planned episode length, preserving the initial clock and never repeating complete state digests. The path uses original compiler transitions and is NOT a reward simulation, policy evaluation or native feasibility guarantee. Fixed-clock Gym observations additionally exclude known visited full states before policy sampling; continuous-clock proposals retain the original joint action admission. The preflight representative policy proposal is explicitly the lowest registered seed per method/representation configuration. Setup status validates the episode-sized source witness. The report checks identical seeded initial tensors across all neural algorithms and representation ablations, not only the primary PPO/untrained contrast. New integration tests require actual ONNX/Gym dependencies; they have not run in the current environment.

## Comprehensive protocol registration (HW-RL-36)

The unified setup has an explicit --comprehensive mode requiring both clock regimes, at least five independent seeds, both original trained MNIST assets, an explicit distinct FPGA target contract and the original hls4ml ten-point grid. Omitting these inputs fails before allocating the paper setup root. Protocol coverage records all supplemental registrations, exact separate HLS budgets, maximum Vivado calls, and source-unavailable external slots. Native budgets are prospective upper bounds, never measured runtime or authorization. An external source-incomplete grid remains registered but cannot qualify as complete matched full-budget evidence. Status revalidates the budgets against original source-pinned plans and supplemental manifests. This mode is source-only; no vendor launch or local action requested at this development stage.

## 2026-12-06 — HW-RL-37 maximum qualified clock-frequency study

- Owner requires agent to find highest feasible clock independently of inference latency. Separate opt-in dense_frequency objective (10 ns reference, reward 10/(10+qualified requested period)-0.005; original independently audited infeasibility -0.05). Legacy latency rewards unchanged. Same source/legal action constraints, all hard gates, 2–32 ns / 0.01 ns native resolution, 500 MHz search ceiling, not global Fmax. Classical adaptive controls optimize the same period objective.
- Separate matched search-clock training/validation/test protocol and separate smoke, same seeds/models/call budgets, frozen weights matched to objective, independent replay, no native launch by preparation. Comprehensive setup now requires this registration and includes all separate budgets. Frequency report compares PPO against random/untrained GNN and latency-trained PPO; shortest qualified period, reciprocal MHz, conditional ratios and latency of the selected fastest-clock design, censoring and ceiling flags. Latency-primary report/publication refuses frequency study to prevent mislabeling.
- Routed follow-up selects fastest qualified HLS clock (ties by latency then earliest trial), requires original strict routed timing/DRC/RTL/ROM evidence before reporting validated requested MHz. No global maximum or board speed claim. Full source/native integration remains unverified; no Actions or local runs requested.


## 2026-12-07 — HW-RL-38 routed clock sweep

The frequency study's separate physical follow-up now preregisters five relative period factors (0.8, 0.9, 1.0, 1.1, 1.25) per selected design, clipped to 2–32 ns, rounded to 0.01 ns and deduplicated. Latency studies retain one original period. The maximum registered Vivado budget for the frequency study is five times the previous single-period budget; actual prepared count may be lower. Every candidate uses the exact same original selected HLS RTL/ROM and original source manifest; only the OOC Tcl clock constraint changes. The manifest's HLS period and the routed requested period remain distinct. This is a fixed-RTL implementation sensitivity study, not a resynthesis of HLS at each period. No monotonic feasibility assumption, no adaptive outcome-based substitution.

Use the existing follow-up --prepare, --run-physical-case ID --authorize-calls 1, and --audit modes on the **frequency full plan** after its complete original HLS audit. Frequency case IDs include the period in centi-ns, e.g. __p0900 for 9.00 ns. Each candidate has its own create-only invocation directory. The read-only audit summarizes fastest observed strict clean-DRC routed requested MHz, incomplete/missing slots and original HLS period for each task/method. It never extrapolates Fmax from WNS or claims a global maximum, board operation or frequency outside the registered grid. An incomplete sweep is explicitly marked. No native calls during preparation or audit. Fresh plans are required at this revision.

## 2026-12-07 — HW-RL-39 primary owner objective: transfer and native search efficiency

Primary research objective: on a previously unseen neural network, jointly choose per-operator parallelism, pipelining and requested clock to minimize independently qualified whole-top latency (HLS cycles × requested period, within numerical/resource/timing gates). Highest qualified clock alone is secondary, not the primary optimization target. A learned initializer should eventually hand a promising complete source-legal architecture to a conventional search that can refine it. Do not equate the current one-edit-per-native-call policy with a zero-native-call complete initializer or a hybrid search; those require a new action/transition/audit contract and matched cold versus warm search experiments.

New latency plans register a heldout native-call efficiency endpoint. For each task/seed and classical or untrained control, use its final-budget qualified best as an offline reference, with preregistered 1.00/1.05/1.10 tolerance factors. Report first native call attaining that threshold for both methods, conditional calls saved, failure/right-censor counts, undefined references, and reach fractions by calls 1/2/5, alongside matched-budget latency. The reference is never disclosed to the policy, is not a global optimum, and does not change training or authorize early termination. All original native calls including infeasible ones count. Incomplete rectangles remain incomplete; no unconditional savings claim from successful pairs alone. Training cost stays separate. New report CSVs search_efficiency_trials.csv and search_efficiency_summary.csv. No additional HLS/Vivado calls for these metrics.

Next protocol: frozen graph-conditioned initializer makes a bounded sequence of source-only edits without native feedback; compiler validates the complete design; first native evaluation is counted; a matched conventional optimizer starts from the proposed architecture, with the same remaining native budget as the cold control. Include untrained initializer plus identical optimizer, frozen RL-only, cold search, and trained initializer plus search; separate training amortization, source proposal counts and vendor wall time. Register and audit initial state, all source-only edits, first native evaluation, search handoff and every subsequent native call before making a hybrid performance claim.

## 2026-12-07 — HW-RL-40 frozen warm-start and matched refinement

Full learned-clock latency plans now register a separate base-test-only, four-arm study: cold default + coordinate refinement; untrained GNN source initializer + identical refinement; trained PPO source initializer + identical refinement; trained initializer + frozen PPO refinement. Each arm uses the exact main per-task native budget, including first evaluation of its initial architecture. Same task/seed and classical rule (incumbent, random legal edit, relative clock or uniform exploration). The initializer rolls out up to min(32,max(4,2*compute operators)) source-only architecture edits with conditional clock means; source-only visited states are distinct from synthesized states. No vendor calls, fake reward or updates before its first native evaluation. This reuses the already-trained incremental policy out of distribution; dedicated multi-edit policy training is NOT implemented here. If no source-novel architecture edit remains it stops rather than pretending it found an optimum.

The main plan and unified coverage include the separate HLS budget. Use python -m rl_environment.experiments.hardware_warm_start --plan-file SEARCH_FULL_PLAN --root FRESH_WARM_ROOT --status, then --run-job ID --authorize-calls EXACT_REGISTERED_JOB_CALLS, or --report FRESH_REPORT_ROOT after all arms/seeds. Every run requires original accepted smoke and independent training/validation audit, frozen objective-matched checkpoint, same original native tool, exact job budget and create-only cases. Independent replay regenerates the source-only initial trajectory, every refinement proposal, and native audit without vendor calls. All qualified/infeasible cases count. Partial jobs remain immutable and are not retried. No native experiment authorized by registration or status. Dedicated warm-start smoke and integration verification remain required before full execution.

## HW-RL-41 warm-start-specific smoke gate

Search-clock latency smoke plans now register the identical four arms on the two original smoke validation graphs, using the smoke checkpoint and exact smoke call budget. Full warm-start run/report requires --smoke-root ORIGINAL_WARM_SMOKE_ROOT; the runner independently rebuilds the compatible original smoke plan and every warm smoke job before full heldout launch. Smoke and full roots must be disjoint. The separate smoke and full HLS budgets are both in unified setup coverage. Do not select initializer depth or refinement hyperparameters from heldout test results. No native launch occurs during registration or status. Full native execution remains unverified until real smoke passes.

## HW-RL-42 terminal-reward source macro-action training kernel

A sampled source initializer now preserves every original categorical/clock draw, including rejected proposals, and composes their joint log-likelihood into one PPO macro-action. Only one independently qualified final HLS result may label the complete trajectory. The critic baseline is the observation BEFORE the first source edit, not a value conditioned on an earlier sampled action. Feasibility supervision still labels the final candidate only. Intermediate edits never receive fabricated reward. Exhausting the bounded proposal menu fails before native evaluation; no hidden retry. The ordinary incremental PPO objective remains unchanged when no macro prefix exists. This is a training kernel, not yet a registered native macro-training campaign/checkpoint handoff. Full integration and a terminal-reward original smoke remain pending.

## HW-RL-43 dedicated macro training and heldout checkpoint

Dense-latency search-clock plans now register a dedicated terminal-reward PPO training job per seed, with the same number of original HLS training evaluations as the incremental PPO arm (all train graphs, repeated seeded permutations). Every training candidate is composed from source-only stochastic edits and receives exactly one original whole-top HLS reward. The final checkpoint alone is frozen. A fifth evaluation arm, macro_trained_init_search, uses that independently replayed checkpoint and exactly the same conventional refinement rule/budget as the original incremental PPO warm-start arm. No heldout graphs enter updates. All registered macro training jobs must independently replay before any warm evaluation; smoke uses only its validation graphs, full warm evaluation requires the separate accepted warm smoke. Training and evaluation HLS costs remain separate in the report and total setup budgets.

Use --run-macro-training sSEED_macro_train --authorize-calls EXACT (optionally --stop-after-episodes N) before --run-job. Resume only at an audited complete episode prefix with --resume and exact remaining segment budget; the optimizer is reconstructed from all original source draws, native audits and gradient receipts. Partial episodes and attempted evaluation jobs cannot be overwritten. No native launch during registration/report. These paths are source-implemented, not full compiler/Gym/native-verified. Fresh plans required.

## HW-RL-44 source-only macro preflight and optimizer replay regression

The existing source gate now exercises greedy and sampled multi-edit source-only initializers for every graph in a dense-latency learned-clock plan with the representative full-feature PPO seed, packages both resulting complete architectures, checks finite joint likelihood, zero policy changes and zero native calls. This uses fresh untrained weights, not heldout training. Added real compiler/Gym/PPO integration regression with explicitly synthetic CPU-only vendor-boundary receipts for complete-vs-segmented macro training, exact policy replay, no duplicate calls and receipt tampering. It must execute with the actual dependencies before native smoke. A completed training job now independently replays its full optimizer trajectory before returning acceptance; interrupted final checkpoint export can be recovered with --resume --authorize-calls 0 only when all original episodes audit and the checkpoint is absent. Matching native training budgets does not match optimizer update counts: macro PPO updates once per complete candidate, incremental PPO once per multi-native episode; report this difference. No native calls or training launched during source development.

## HW-RL-45 literature-driven extended and informed search controls

Full dense-latency warm-start experiments now run 30 original native calls for both cold coordinate and cold bottleneck controls, while learned/untrained arms use 10. Smoke cold controls use twice the ordinary smoke budget. The equal-budget comparison uses the first 10 (smoke: ordinary budget) trials of the same original cold trajectory; the longer reference uses all 30. The pressure-based bottleneck rule is an internal heuristic, not AutoDSE reproduction. Cold, untrained and macro-trained starts use the same informed rule and seed. All source legality and original HLS qualification requirements remain. New report exports equal-budget summaries (crossed seed/task exploratory intervals on two preregistered primary hybrid contrasts), topology/family strata, extended-budget target attainment and training cost amortization. Retrospective targets are not an operational stopping oracle; missing/censored targets prevent an unconditional break-even claim. Per-seed call-count break-even is reported only if every registered target pair succeeds and mean calls saved is positive. Original vendor durations are not end-to-end wall time. Budget rises prospectively; fresh plans required.

## HW-RL-46 completed-network recovery and exclusive warm jobs

Warm-start evaluations can now run with --stop-after-tasks N and exact --authorize-calls N*REGISTERED_CALLS_PER_TASK; resume with --resume and the exact additional authorized budget. Reconstruct and independently audit every original task in the contiguous prefix before a new vendor call. Partial cases/tasks remain fail-closed; never retry an incomplete original invocation. Completion triggers full independent replay. Local flock serializes writers for each warm evaluation/macro-training job; lock files are outside original case inventory. Read-only status distinguishes fresh, complete inventory requiring audit, prefix requiring audit and blocked partial/unsafe cases; it does not infer a passed audit. This does not make an interrupted individual vendor call retryable.

## HW-RL-47 same-label supervised graph QoR control

A separate two-layer directed graph QoR predictor (64 hidden, 12 CPU epochs, batch 16) fits source-only complete architecture snapshots collected during independent macro training replay. It predicts feasibility and qualified log latency; no infeasible latency is fabricated. Only original training tasks contribute labels; a missing qualified training label blocks this control. Weights and corpus hashes are regenerated during audit with frozen CPU runtime. No additional HLS labels or test-time fitting. The random-pool and supervised arms each generate the same seeded eight complete source-only candidates; the former takes the first and the latter ranks by predicted feasibility times normalized latency utility. All candidates, selection and predictions are archived and replayed; predictions never authorize native rewards. Both arms use identical subsequent coordinate refinement and short native budgets. The supervised model shares macro PPO's data-acquisition distribution, so this is a same-data control, not an independently sampled HARP/Active-CEM reproduction. Training costs count the original labels for standalone deployment but do not add them twice to the total campaign budget. CPU fitting is replayed rather than persisted, potentially expensive; no wall-time claim. Fresh plans and separate smoke required.

## HW-RL-48 publication exports and source-pool integration gate

Source preflight now packages two representative complete random source candidates per graph in learned-clock latency studies in addition to the greedy and sampled macro candidates; actual supervised inference remains eight candidates. The real compiler/Gym/PPO CPU fixture integration regression now collects the complete audited training corpus, checks deterministic supervised fitting and heldout source-pool replay, and refuses to release partial/tampered corpus data. Synthetic fixture labels are not native evidence. Reports add architecture_and_native_costs.csv (first/best qualified HLS latency, requested clock, cycles, resources, initial mapping, source proposal lower bound and recorded vendor duration), three separate SVG/PNG publication plots (paired win score, feasibility coverage, extended target reach over ALL registered pairs). These plots cannot claim physical Fmax or end-to-end wall-time speedup. Training/validation predecessors are independently audited once per invocation rather than once per seed. Full compiler integration/native smoke still required.

## HW-RL-49 — prospective internal OOC timing qualification
RL follow-up Tcl now requests full min/max timing, verbose check_timing and unconstrained path reporting, and appends the measured clock-object identity/count/period to the same fresh attested timing report. Qualification requires setup, hold and pulse-width worst slack nonnegative, total negative slack zero, zero failing and nonzero total endpoints; zero no_clock, unconstrained_internal_endpoints, multiple_clock, loops, generated_clocks and latch_loops checks; single expected research_clock on ap_clk at the requested period; complete routing, utilization and clean DRC. Missing/ambiguous evidence fails closed. External I/O delays and board-level timing remain unqualified by design. Legacy non-RL Tcl stays unchanged. Synthetic report fixtures do not verify actual Vivado 2023.2 format or execution; real native smoke is required.

## HW-RL-50 — matched hybrid physical validation
Register before results one base graph per operator family/topology stratum (smoke: one fixed validation graph), lowest registered seed, seven selections: cold coordinate/bottleneck equal and extended budgets, both macro warm refinements, supervised warm control. Select minimum qualified HLS latency then earliest trial in the original registered prefix; no substitution for infeasible/missing RTL. Stage identical original RTL and ROM at .9/1/1.1 times its original period, clipped to bounds and deduplicated. Maximum 21 Vivado invocations per selected task; no new HLS. Separate smoke must finish all source-ready routed cases with at least one fully internally qualified route; full run pins Vivado identity. CLI python -m rl_environment.experiments.hardware_hybrid_physical --plan-file PLAN --warm-root WARM --root PHYSICAL --prepare, --run-case ID (repeat for explicit batch) --authorize-calls EXACT, or --audit. Full additionally needs --smoke-warm-root and for execution/audit --smoke-physical-root. Original evidence and outputs disjoint; no retry of attempted case. Derived HLS cycles times routed period is not measured RTL or board inference latency. Native tool compatibility not yet verified.

## HW-RL-51 — local phase orchestration
Warm CLI now supports --run-phase train or --run-phase evaluate with exact aggregate fresh native authorization from --status. Complete original jobs are replayed before any new work, partial jobs block the phase and must be explicitly recovered at task/episode boundaries. A phase shares prerequisite training/validation, checkpoint and supervised corpus audits across its jobs, with exclusive per-job locks and a total smoke-based disk floor. Zero-call phase independently audits completed inventory. Full paper setup status exposes warm phase inventories at conventional sibling roots search/warm_smoke_native and search/warm_full_native. Execution remains local foreground only, no GitHub Actions, no implicit native calls from status. These phase paths have not yet been executed against the installed compiler/vendor tools.

## HW-RL-52 — secondary trained application hybrid evaluation
Full plans include supplied original trained MNIST MLP/CNN assets in all frozen warm-start evaluation arms, after the base catalog. These models never enter macro training or supervised fitting; primary paired stats, bootstrap, figures and amortization remain restricted to base test graphs. Separate per-model application budget curves, final-budget seed summaries without population intervals, extended target trials, and explicit workload tags are exported. Their original HLS-selected RTL also enters the secondary physical cohort with the same seven selections and three-period budget. With two trained models and five seeds, this adds 1,400 HLS evaluation calls and up to 42 Vivado calls, no additional training calls. Existing asset verification pins original model and sample files. Sample-level numerical conformance is not full classification accuracy, and OOC timing is not board latency or energy. No claim of MLPerf compliance. No native or model-training call authorized.

## HW-RL-53 — dedicated macro-policy representation ablations
The full learned initializer is now compared with separately trained terminal-reward PPO variants disabling message passing or compiler-semantic contract features. Same initial parameterization, seed, ordered training graphs, source edit-depth rule, native training budget, optimizer hyperparameters and subsequent coordinate search. Checkpoints pin variant and cannot be substituted; only the full variant's independently audited labels feed the supervised comparator. These are secondary contrasts; the two original primary contrasts are unchanged. Trial-history ablation is not meaningful during zero-feedback initialization. With 100 train/20 base test graphs, five seeds and ten calls, two variants add 10,000 training and 2,000 base evaluation HLS calls (plus 200 if two application models included). Smoke registers all variants too. No HLS execution or checkpoint training authorized. This isolates representation channels within the policy, not external reproduction of GNN4HLS/HARP.

## HW-RL-54 — budget-preserving adaptive clock refinement
All classical hybrid arms now use the same zero-based native trial indices 1+3k for a clock-only probe around the current best qualified (or latest if none qualified) architecture. Prior periods must come from the identical complete source requests and original audited HLS feedback; timing-infeasible incumbents prioritize relaxation, otherwise the first proposal is faster. Local radius shrinks with observations, nearest sampled neighbors supply midpoint probes, canonical 10 ps bounds and visited states prevent duplicate evaluations. Both directions remain explored, no assumption of monotonic feasibility or global optimality. Unavailable novel clock proposals fall back to the original search. No extra HLS calls; the first ten cold trials still form an identical prefix independent of the longer budget. Audit records architecture identity excluding clock, proposal list and timing witness; report records clock-only calls and distinct request sets. HLS may reschedule the same requests when the period changes, so selection is still minimum qualified cycle-times-period, not minimum period alone. Routed fixed-RTL clock sweep is a separate experiment.

## HW-RL-55 — prospective capacity from independently audited warm and physical smoke
Warm CLI --capacity --smoke-root ORIGINAL_WARM_SMOKE (full plan/root) separately projects macro-training and evaluation storage and serial recorded Vitis time from their complete original warm-smoke case inventories. All smoke audits/replays run before collecting sizes and vendor durations. Inventory of completed and partial full jobs is not an independent audit; unknown blocked jobs counted at their registered maximum, no implied retry or authorization. Combined disk floor uses per-cohort largest smoke case, 1.5 multiplier and one 1 GiB reserve. Hybrid physical CLI --capacity --smoke-warm-root ... --smoke-physical-root ... projects its full preregistered maximum from complete original routed smoke, can precede full HLS work. Explicit full Vivado batches additionally check conservative free space. Estimates exclude Python policy/source/audit overhead, are not runtime/storage guarantees, and do not authorize any native calls. Setup includes separate hybrid physical and warm aggregate budgets; existing main/supplemental budget fields remain distinct.

## HW-RL-56 — learn when to finalize the architecture
Production source-only macro initialization interprets action index zero as STOP with its own conditional requested clock, including unchanged clock and zero architecture edits. The ordinary native Gym still interprets index zero as clock-only. The policy may finish before the bounded graph-size-dependent maximum; sampled STOP contributes its categorical/Beta likelihood to the terminal PPO macro, with no synthetic intermediate reward. Greedy heldout initialization uses the same STOP interpretation for macro, untrained and incremental-policy warm starts (incremental policy was trained with different semantics; disclose this). Random-pool comparator retains its bounded random edit mechanism. Source receipts distinguish policy stop, depth cap and greedy menu exhaustion; sampled exhaustion still blocks native label. Source-only preflight packages and checks both deterministic and sampled complete architectures for all three representation variants, including shared initial tensors, zero native calls and unchanged weights. Actual end-to-end source gate and new macro stop integration test remain required. Family taxonomy currently has dense and convolutional families in both train and test; topology holdout is not operator-family holdout.

## HW-RL-57 — balanced operator-family transfer
Separate family-only terminal-reward macro PPO policies train from scratch (no incremental weights), using matched seed, graph count, schedule length, hyperparameters and native calls. Every frozen policy evaluates all heldout base tasks from its own and other registered families. This yields same-family versus cross-family contrasts on the identical target networks and a reused audited cold-coordinate prefix; no extra cold calls. Exact actual training-task provenance replaces the previous all-available-training-graphs declaration and family checkpoint identity is independently verified. Family results are secondary/descriptive, not pooled into the primary hybrid endpoint; unseen broad family does not prove unseen individual operators. CLI python -m rl_environment.experiments.hardware_family_transfer --plan-file PLAN --root FAMILY --status / --run-phase train|evaluate --authorize-calls EXACT / --run-job ID --authorize-calls EXACT [--resume --stop-after N] / --report OUTPUT --warm-root ORIGINAL_WARM. Full requires --smoke-root FAMILY_SMOKE. Separate smoke replays both policies and heldout evaluation, not a superiority gate. Paper status and coverage include family budgets and root conventions. Balanced two-family 50+50 train/10+10 test, five seeds, ten calls: 5,000 training and 2,000 evaluation calls beyond existing warm study (smoke separate). No application models in family transfer. All original native evidence retained; no implicit calls or retries. Local integration/native verification pending.

## HW-RL-58 — complete local execution manifest
After the source-only paper gate, use python -m rl_environment.experiments.hardware_execution_manifest --root STUDY. The manifest revalidates the setup and enumerates dependency-ordered main fixed/search and frequency phases, warm/family smoke and full phases, capacity, original followups, hybrid routed smoke/full, optional target transfer and external case slots, and all registered reports. Native HLS/Vivado maximum sums must exactly reconcile with coverage, including unavailable external slots and dynamic physical upper bounds. The manifest itself runs zero native calls. Select ONE stage with --run-stage ID and --authorize-calls EXACT (native phases), plus --case-id ORIGINAL_ID for dynamic reference/physical cases. Underlying audited commands validate actual remaining counts and prerequisites; dependency order in the manifest is advisory, not a bypass or cached acceptance. Read-only stages require no authorization; unavailable cases cannot run. Runs foreground with the same Python executable and no shell interpolation or automatic retries. Physical IDs are available only after the original prepare receipt. Native smoke and actual results are still required.

## HW-RL-59 — zero-additional-call macro training diagnostics
Independent macro optimizer replay now optionally releases per-episode diagnostics only after a complete original checkpoint audit. Warm and family reports export macro_training_diagnostics.csv and macro_training_pass_curves.csv, one complete shuffled training pass per registered task set. Record qualified fraction, reward, requested period, architecture edit count, learned STOP fraction, source draws, gradient norm/clip fraction, cumulative unique task-design pairs and conditional geometric latency ratios to the first pass on identical tasks qualified at both points. No imputed failed latency, no pooling raw latency across graphs, no heldout performance inference from training curves. No new native calls. The source-only shell gate also writes execution_manifest.json after all existing tests/setup/readiness. Family checkpoint network regime now explicitly records family rather than the mixed-family hyperparameter template. All full compiler/vendor paths still require local verification.

The source gate atomically installs its manifest after successful reconciliation. The local manifest command also accepts --status to include current readiness/phase inventories; maximum registered budgets are not remaining authorization. Integration regressions cover real catalog/plan manifest reconciliation, exact family-only checkpoint provenance, and diagnostic collection withholding on tampered original training receipts. Those integration regressions are not native evidence and require the complete installed dependencies.

## HW-RL-60 — complete source-receipt validation
Paper setup and subsequent readiness now validate each task's original input fingerprints, successful host-float check, initial and preview package fingerprints, episode-sized source-walk, and (where registered) all three macro-policy variants plus the distinct source pool and sampled termination records. Frequency readiness uses the same validator. Receipt validation is source-only consistency checking, not an independent rerun or native qualification. Existing setup fixtures model the full receipt. New pure regression tests cover missing, duplicate, inconsistent and unregistered evidence.

## HW-RL-61 — checkpoint recovery and atomic publication
Macro inventory checks exact episode directories and files, job metadata and final checkpoint file inventory. All native episodes present but no checkpoint is now FINAL_CHECKPOINT_RECOVERY_REQUIRED, not completed. It blocks bulk phases, projects zero additional native calls, and requires explicit existing --resume --authorize-calls 0 (warm --run-macro-training ID; family --run-job ID). Final checkpoint writes stage outside immutable job inventory and publish only a complete new checkpoint directory; never overwrite an original partial checkpoint. Full replay remains mandatory. Source preflight's random pool may contain repeated candidate draws, matching the registered random pool control; both entries must still be packaged. Distinct pool cardinality is reported, not assumed. No automatic native retry.

## HW-RL-62 — explicit local follow-up batches
Reference HLS and original/hybrid OOC Vivado follow-ups support repeated original case IDs with exact distinct-call authorization. Local manifest dispatch accepts repeated --case-id values and resolves the original command's repeated case flag. One batch revalidates the original study/selection once, rejects unknown, duplicate, unavailable or already-attempted cases before any launch, and preserves each case's original evidence and create-only launch lock. Reference batches check storage for their total authorized HLS calls. No auto-retry, no implicit case selection, no budget expansion, no claim of native qualification. Existing single-case commands retain their result shape.

## HW-RL-63 — structured paper-wide local campaign
The paper campaign registers eight research questions and partitions the existing execution manifest into smoke-first and full blocks. All registered smoke/capacity stages precede any full training or evaluation. No new native evaluations. Run source-only --plan or --status via python -m rl_environment.experiments.hardware_paper_campaign --root STUDY. The plan includes block-specific HLS/Vivado upper bounds, dependencies and result-stage/claim mapping. Actual foreground execution requires --run-block smoke or full and exact --authorize-hls-max N --authorize-vivado-max M from the remaining block registration, including any unavailable-slot upper bounds. The runner delegates to existing original audited CLI commands, reserves the registered maximum, launches only source-ready prepared physical cases, and records actual authorization (not measured native call counts). Unavailable external slots and no prepared physical selection are retained, never replaced. Capacity failures, incomplete physical evidence, or command failures stop the block. The create-only journal pins stage commands, stdout/stderr, original derived results and artifact hashes; completed stages are not launched again, interrupted stages block automatic continuation. This initial bulk runner assumes fresh unjournaled native stages; use existing explicit individual recovery tools for partial evidence (journal reconciliation after manual recovery is not yet implemented). Do not delete the journal or original cases to retry. Once all registered stages have original successful receipts, --collect FRESH_OUTPUT copies indexed report artifacts and typed result summaries, creates paper_results_manifest.json with eight RQs, evidence limitations and hashes. Collection is zero-native and reuses original independently audited derived reports; it does not re-audit raw native evidence. It does not claim statistical superiority or full coverage for unregistered/unavailable comparisons.

The source gate now also publishes paper_campaign_plan.json atomically. For an interrupted journaled phase after manually completing/recovering the original native jobs, use --reconcile-stage STAGE_ID: invokes the original phase/smoke runner with exactly zero authorization, or read-only audit/capacity, and preserves both the failed and reconciliation logs. Incomplete native work still blocks; no native retry. Recovery of interrupted create-only prepare/report or individual transfer/external/case stages is not yet automated, and a failed reconciliation itself is retained and blocks further automatic execution. Phase result status is validated in addition to subprocess exit code.

## HW-RL-64 — whole-paper capacity before full native execution
The new paper campaign --capacity mode derives per-stage projected vendor time and storage from completed smoke-stage original invocation inventories (main, frequency, target-device, warm macro/eval, family train/eval, and hybrid routed smoke). Counts must match original registered calls or prepared routed cases; all evidence must lie on one destination volume. It combines the remaining registered HLS and Vivado maxima into one 1.5x largest-observed-case floor plus a single 1 GiB reserve, excludes source-unavailable slots, and labels original reference/external/physical extrapolations as proxies. Full block admission automatically checks this combined floor; comprehensive setup refuses unprojected native stages. Noncomprehensive fixed-only protocols may have no routed smoke proxy and disclose that missing estimate. Projection uses original journaled smoke audits, not a fresh raw audit, does not include Python/report overhead, and is not a storage/runtime guarantee. No new native evaluations. Run --capacity after the smoke block; serial vendor time may be much smaller than end-to-end execution time.

## HW-RL-65 — original stage reconciliation and exact admitted cohorts
The paper runner validates every executed reference/physical batch against its exact admitted case IDs (including independently audited negative outcomes). Explicit --reconcile-stage can independently audit a completed original case batch, frozen target-device job or original external case, without any native launch. An interrupted read-only prepare/report can be rerun only if its create-only output does not exist. Reconciliation attempts are numbered and retain all prior logs, including failures; no automatic retry or native authorization. Missing original receipts and partial create-only artifacts remain blockers. Journal hashes stream large files rather than loading them wholly or imposing a 128 MiB file limit on report hashing. Native execution after a partial case batch still requires manual explicit authorization of its never-attempted remainder, followed by zero-call reconciliation. Source/native end-to-end tests still required.

## HW-RL-66 — paper-ready cross-study tables
The collected bundle now includes paper_evidence_index.csv (each research question mapped to actual collected files and limitations), paper_stage_budget_ledger.csv (registered maxima versus original authorization, not claimed actual native calls), paper_physical_cases.csv (every original selected/unavailable case, requested period, strict qualification, routed resources, setup/hold/pulse-width slack and endpoint counts, DRC), paper_routed_clock_sweeps.csv and paper_reference_cases.csv. Physical observations must match the original preparation IDs exactly. No missing latency/resource values are imputed, no board latency or global maximum frequency is claimed, and no new native calls are introduced. All CSVs are included in the bundle hash manifest.

## HW-RL-67 — independent final paper result regeneration
After the complete original campaign, --verify-results reruns every registered report/publication and reference/physical audit with zero native calls, using fresh temporary derived-report directories. Numerical CSV hashes, structured JSON and final result objects must match the original audited results; publication manifests independently bind their full file inventory. Regenerated figures must exist and be nonempty, but metadata-dependent figure bytes and visual equivalence are not compared. Original output artifacts and journal are revalidated after verification. --collect-verified FRESH_OUTPUT performs this extra independent report-stage audit before collection and includes paper_independent_verification.json bound to completed-stage receipts. Prefer it for manuscript preparation. This is report-stage re-auditing, not a second experimental replication or proof of superiority; unavailable/incomparable observations remain disclosed. Existing --collect remains hash-only. No extra native budget.
