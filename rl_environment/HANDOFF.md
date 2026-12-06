## 2026-12-06 — HW-RL-37 maximum qualified clock-frequency study

- Owner requires agent to find highest feasible clock independently of inference latency. Separate opt-in dense_frequency objective (10 ns reference, reward 10/(10+qualified requested period)-0.005; original independently audited infeasibility -0.05). Legacy latency rewards unchanged. Same source/legal action constraints, all hard gates, 2–32 ns / 0.01 ns native resolution, 500 MHz search ceiling, not global Fmax. Classical adaptive controls optimize the same period objective.
- Separate matched search-clock training/validation/test protocol and separate smoke, same seeds/models/call budgets, frozen weights matched to objective, independent replay, no native launch by preparation. Comprehensive setup now requires this registration and includes all separate budgets. Frequency report compares PPO against random/untrained GNN and latency-trained PPO; shortest qualified period, reciprocal MHz, conditional ratios and latency of the selected fastest-clock design, censoring and ceiling flags. Latency-primary report/publication refuses frequency study to prevent mislabeling.
- Routed follow-up selects fastest qualified HLS clock (ties by latency then earliest trial), requires original strict routed timing/DRC/RTL/ROM evidence before reporting validated requested MHz. No global maximum or board speed claim. Full source/native integration remains unverified; no Actions or local runs requested.

## 2026-12-06 — HW-RL-34–36 external grid, episode viability and comprehensive protocol registration

- Original hls4ml fixed-grid baseline now registers ten nominal precision/reuse points per dense fixed-clock base-test task (16/6 and 12/6, RF 1/2/4/8/16); first point is the existing default. Uses original hls4ml compiler, not a third-party optimization algorithm reproduction. Duplicate firmware/source failures/unaudited calls remain noncomparable, not infeasible. Only full matched original native prefixes qualify a complete-cohort budget comparison; deterministic external grid shared across seed cells, no independent replication claim.
- Source preflight now proves one deterministic complete episode-sized architecture-only path per task, no native calls/rewards/updates. Fixed-clock observations mask known visited complete states; original continuous-clock admission unchanged. Representative source-policy seed explicitly pinned to lowest registered seed per configuration. Matched neural initialization audit includes all ablations. These are source witnesses, not guarantees of native feasibility or every policy trajectory.
- Comprehensive source setup requires both clocks, >=5 seeds, both original trained MNIST assets, explicit transfer target and original hls4ml grid. Coverage and separate HLS/Vivado budget upper bounds plus unavailable source slots are persisted and revalidated; no silent omitted supplements. No automatic native launch.
- Three isolated CPU grid tests passed, exact committed module/test hashes 752326948c3266a1cfcaba4ec40547289ac01f76 and 700a17bf5484bb9a1bb1ed61235d8afb7c946fae. Complete integration/source-generation tests pending: current container cannot resolve github.com and lacks ONNX, Gymnasium, hls4ml. No GitHub Actions, vendor tools or training executed; do not ask owner to run locally yet.

## 2026-12-06 — HW-RL-32/33 optional device-transfer and original external compiler studies

- Zero-shot transfer reuses exact frozen source-device PPO weights, original heldout ONNX and samples, seed/task order and HLS budgets on an explicitly specified distinct FPGA part/resource contract. Same Vitis backend; device identity is not a learned embedding. Mandatory separate retargeted smoke, independently audited source and target evidence, matched random/untrained GNN target controls. Target policy updates prohibited. Report matched source/target curves and retention of learning advantage; no causal cross-device speed claim.
- Original hls4ml 1.3.0 default one-shot comparator uses dense base-test graphs only, source-only original generator with in-memory metadata compatibility adaptation, original ONNX Runtime reference samples, source/config/hash revalidation, explicit single foreground CSim+CSynth call, fresh output and XML hashes, same part/clock/uncertainty/numeric tolerance/resource gates. Missing, unsupported, interrupted or incomparable observations remain explicit; not a full-budget external DSE or a bit-equivalent/physical performance claim.
- Unified setup optionally registers both supplements before native work and records separate call budgets/manifest hashes. Status exposes prepared and unavailable cases. Four isolated CPU tests of extracted target admission/retargeting and external float32 serialization/build options passed. Full repository integration and native hls4ml compatibility remain unverified; no native tools, training or GitHub Actions used. Owner's workstation must not be asked to run yet. Target limits require explicit selection; no inferred capacity.

## 2026-12-05 — HW-RL-31 matched clock study comparison

- Prospectively register fixed-vs-learned clock comparisons for PPO, random and untrained GNN on identical base test tasks, seeds and HLS budgets. Both complete original full studies and the identical native tool identity are required; compare feasibility-first win scores, conditional ratios and the descriptive change in learning advantage versus each control. Neither clock cohort is independent, and both training and evaluation regimes change; this is not isolated causal evidence for the clock head.
- Create-only paired budget/learning-advantage CSVs and source/plan-pinned summary; no vendor calls. All incompleteness and censored latency preserved.
- Owner requested no GitHub Actions: workflow removed in e1681dd. Do not create or dispatch GitHub Actions for this research. Full integration qualification remains unverified; isolated CPU checks are not a substitute.

## 2026-12-05 — HW-RL-28–30 complete prospective paper setup and evidence workflow

- Create-only paper setup registers fixed and learned clocks, shared topology-diverse 100/20/20 base cohort, all 14 treatments (six trained incl. three representation ablations, eight controls), five seeds by default, intermediate PPO checkpoints, independent smoke, optional private trained MNIST supplement, source preflight receipts and exact budgets. Both regimes share graphs and cannot be treated as independent samples. No native launches by setup.
- One foreground paper source gate runs dependency checks, compileall, focused/full pytest, compiler-binding check, setup and read-only revalidation. Source and runtime identity, task hashes, plan and preflight receipt hashes pinned. Capacity estimates require real audited smoke case sizes and durations, are descriptive only. Seven isolated tests of exact committed capacity module passed; repository integration not yet executed here.
- Publication bundle requires complete independently audited full cohort; primary base-task matched budget curves, checkpoint validation curves, native costs and tables in PDF/SVG/CSV, hashed manifest. Undefined conditional latency remains missing. No physical or superiority claim.
- Default initial-architecture reference uses one separate original HLS call per test task; preselected family/topology cells, smallest seed, random/untrained/PPO physical follow-up retains infeasible and unsupported cases without replacement. Stage exact original RTL/ROM and use separate explicit one-case Vivado OOC authorization; require fresh matching reports and strict clean DRC/timing for E4. No board deployment or physical runtime measured. Physical follow-up is a small descriptive subset, not a population-wide test.
- Fixed scenario manifest schema filtering and independent audit CPU RNG preservation. Full native and integration qualification pending. External original tools and true cross-device transfer remain separate protocols; no superiority claims against unexecuted external tools.

## 2026-12-05 — HW-RL-26/27 compiler features and explicit phase workflow

- HW-RL-26 source-derived logical tensor lifetime/fanout/bit-size/endpoint and lowered tiling geometry/nominal lane descriptors are now visible to the shared GNN. Optional --contract-ablation masks only these new type-specific columns while preserving the original graph and model parameter count. Representation is pinned in policy, optimizer, plan and audit provenance. These are source features, not actual allocated memory or HLS timing.
- HW-RL-27 --run-phase train|validation|test runs only one explicitly authorized full-study phase in the foreground. Exact remaining fresh budget, audited complete earlier phases, pinned smoke and native identity; no automatic continuation to the next phase or retry of partial roots. --status exposes remaining fresh calls by phase. Resume a partial job individually at audited episode boundaries.
- Full workstation regression and actual native smoke remain required. New tests are CPU fixture tests, not scientific measurements. Do not mix earlier source-pinned studies.

## 2026-12-05 — HW-RL-25 literature positioning and original trained application intake

- Added related-work/evidence matrix with IronMan-Pro, AutoDSE, gnn4hls, HARP, AutoAnnotate, DAPO, HAQ, AutoDNNchip, LIFT, MailoHLS, HLSFactory, HOLMES-HLS and COLA. Scope novelty to testable compiler-contract action and transferable native-feedback hypotheses, not first use of RL/GNN or actual HLS feedback.
- Optional create-only private MNIST MLP/CNN supplement reuses existing compiler research trained-asset checks, hashes original metadata, ONNX, inputs and labels, verifies exact canonical selected input prefix and reserves both models for test. Revalidates before load/audit. No training/download/native execution or model payload publication. Native class accuracy is not measured by this RL pipeline.
- Supplementary application tasks are excluded from registered primary base-catalog contrasts; secondary workload-provenance strata are exported separately. Same hardware constraints and matched native budgets apply. Source support/feasibility remains a real gate, not promised.
- Added CPU fixture admission/tamper tests; full workstation source and native validation pending.

## 2026-12-05 — HW-RL-24 literature-driven informed search and Pareto evidence

- IronMan-Pro (IEEE TCAD 2023, 9803218) already combines RL and GNN prediction for multiobjective HLS DSE; AutoDSE (arXiv:2009.14381, TODAES 2022) uses bottleneck-guided coordinate search. Do not claim novelty merely from RL+GNN or multiobjective DSE.
- Optional --bottleneck-control registers a simple original pressure-guided coordinate control. It uses latest audited whole-network resource/timing/numerical gates, current source mapping features, 25% random exploration, source masks and exact same native-call budget. No pretrained predictor, no extra HLS, not an implementation or reproduction of AutoDSE. Default study budget unchanged unless enabled.
- Secondary per-task/seed/budget Pareto exports use qualified latency and all five original resource counts, preserving empty frontiers and duplicate objective vectors. Weak and strict directional coverage distinguished; no pooling incompatible tasks, no arbitrary hypervolume reference, no changed RL reward or multiobjective policy claim.
- New source tests committed; workstation and original native validation remain pending.

## 2026-12-05 — HW-RL-23 test isolation and matched policy initialization

- All preregistered training and validation jobs across every seed must pass independent audit before any test job is launched or reported, including optional intermediate checkpoints. Plan order is topological; no test outcomes can decide which development jobs run within the registered study.
- Record CPU runtime versions/thread settings and stable named-tensor initial/frozen policy hashes. Independent audit reconstructs seeded initial weights and frozen checkpoint digest; evaluation checks weights remain unchanged each completed episode. Resume requires original numerical runtime; audit now also requires matching runtime identity. This is not a full replay of gradient dynamics or a guarantee of bitwise reproducibility on different machines.
- Main trained-PPO versus untrained-GNN comparison requires identical initial policy tensors and numerical runtime. Added seed-initialization, changed-weights and all-seed test-gate regressions. No native results or executed repository tests claimed.

## 2026-12-05 — HW-RL-22 prospective frozen validation learning curves

- Opt-in full-profile `--learning-curve` preregisters frozen PPO evaluations at 25%, 50%, 75% of training, plus existing untrained and final validation controls. Intermediate jobs use independent original native calls, matching validation schedules and source-pinned checkpoints. All depend on completed audited training; no test selection, online adaptation, early stopping or cherry-picking. Only final checkpoint is tested.
- Extra default cost 600 original Vitis calls per seed; 1,800 for three seeds. Cost CSV attributes intermediate runs to PPO, not independent algorithms. Validation curve export reports complete matched seed/task rectangles against untrained; absent measurements remain missing.
- Report requires audited predecessors before admitting a dependent job, preventing an invalid training or validation root from supporting a supposedly complete downstream evaluation.
- Added CPU-only plan/report regressions; full repository and native tests pending.

## 2026-12-05 — HW-RL-21 topology-diverse and stratified benchmark protocol (source only)

- Optional `--topology-diverse` 140-graph catalog preserves the default native budget but changes the synthetic study design: dense chain, deeper chain, skip connection; convolutional chain, two-convolution, pool; dedicated unseen parallel dense and residual convolution topologies. Default eight fixed reference inputs per graph include zero, positive/negative constant and alternating sign stress patterns plus deterministic random inputs. All weights are synthetic, not trained application networks.
- Registered ordered connectivity/operator skeleton fingerprints (shape/attribute-agnostic, not graph-isomorphism canonicalization) distinguish seen-topology shape generalization from unseen-topology tests. Half the default diverse test cohort (10/20) has reserved skeletons absent from training and validation. Full graph fingerprints still enforce unique graphs; no unseen operator-family claim.
- Report secondary heldout-stratum and operator-family descriptive results for the two preregistered primary contrasts, without subgroup significance intervals. Real compiler source tests for eight templates and full deterministic cohort composition added; workstation validation pending.
- Do not silently substitute synthetic results for trained application benchmarks. New diverse plans require full source preflight and matching real smoke acceptance; existing historical plans are immutable.

## 2026-12-05 — HW-RL-20 preregistered statistical and cost endpoints

- Primary paper contrasts are frozen PPO versus random search and frozen PPO versus never-trained shared GNN on final-budget test graphs. Feasibility-first paired win score counts feasible versus infeasible as a win, lower qualified latency as a win among both feasible, and both-infeasible/equal latency as ties. Conditional geometric latency ratios are explicitly conditional on joint feasibility.
- Budget-by-budget matched rows, complete registered seed × graph rectangles, per-seed summaries, and exploratory crossed seed/task percentile bootstrap intervals for primary final test endpoints only (4,000 deterministic resamples; at least five seeds and ten tasks). Default three-seed study reports descriptive values without intervals. No p-values or superiority claims.
- Export training, validation and test call costs separately, plus recorded original vendor duration. Report staged audited job rows transactionally. No automatic inference from absent or partial jobs; no vendor calls by analysis.
- Statistical numerical core exercised in local CPU isolation (three tests passed), but integrated repository regressions and actual Vitis runs remain unverified. These are prospective endpoints, not experimental results.

## 2026-12-05 — HW-RL-19 source-package and continuation integration gate (source only)

- Source preflight now builds the actual original HLS C++/testbench/Tcl in a temporary directory for the initial and each unique fresh-policy proposal, hashes their inputs and verifies exact task attribution; no licensed tools execute. It also executes original GCC host-float reference validation on the initial configuration's first sample and records the existing float32 reference-range audit. These checks are E1/E0 only, not bit-exact fixed-point or native QoR evidence.
- Added CPU-only integration regression using actual compiler, Gym and PPO optimizer across uninterrupted versus segmented/resumed two-episode campaigns, plus random control. Vendor calls are explicitly replaced by synthetic test fixtures; compares full trial journals (except root paths), unchanged old cases and exact final optimizer/RNG tensors. No fabricated native result may be used for research.
- Avoid repeatedly hashing every training graph for each audited episode. The new tests are committed but have not been run on the workstation.

## 2026-12-05 — HW-RL-18 experiment correctness closure (source only)

- Source preflight now forwards all registered study method/representation configurations on actual compiler-derived observations and verifies novel legal proposals without calling Vitis or training. These are fresh-policy checks, not predictions of trained-policy performance.
- Frozen learned evaluation requires structural training fingerprints in addition to original ONNX byte hashes, including separate manifests. Original training provenance and exact optimizer update counts are checked in independent campaign replay; frozen/classical journals may not contain gradient receipts. These are integrity checks, not replay of gradient dynamics.
- Private policy/Adam restore rejects malformed shapes, dtype and nonfinite tensors; canonical absolute native paths permit consistent case replay. Installed new experiment/report/suite entry points have dedicated regression tests.
- Workstation execution and licensed native smoke remain unverified. Do not mix old source-pinned studies with this revision.

## 2026-12-05 — HW-RL-17 foreground acceptance workflow (source only)

- Added a one-command workstation CPU/source gate script: focused/full regressions, dependency and compiler binding checks, fresh six-graph catalog and actual source preflight. It never authorizes Vitis synthesis.
- Added read-only experiment status, plus explicit exact-budget foreground bulk smoke. Completed jobs are independently audited and not rerun; existing partial jobs block automatic retry. No background execution. Full experiments remain individual authorized jobs after accepted smoke.
- Experiment evidence reports now compare all available matched heldout methods within seed/split, including trained-vs-untrained and classical controls, preserving censoring and avoiding claims of statistical superiority.
- New source and regression tests remain unexecuted on the user's workstation; no actual native experiment or publication readiness claimed.

## 2026-12-05 — HW-RL-16 native experiment acceptance (source only)

- Default 40-call smoke stays available. Extended smoke now uses four calls per episode (104 total without representation ablations) to exercise actual adaptive acquisition after initial observations. Extended full budget remains 21,000 calls.
- Added read-only smoke acceptance: all preregistered jobs independently audited, at least one qualified original measurement in each exposed split/family, consistent nonempty original Vitis executable/version receipts. No positive learning or superiority requirement.
- A full preregistered native launch requires a hash-pinned smoke plan on the same source with identical hardware/clock/reward/control settings, no exposed smoke graph overlapping full heldout tasks, installed Vitis identity matching accepted smoke and sufficient disk for the authorized segment (smoke-derived floor, not a storage guarantee). Full reports exclude tool-identity mismatches.
- New tests cover missing acceptance, version mismatch and coverage failure; no licensed calls or workstation tests executed here. See the runbook.

## 2026-12-05 — HW-RL-15 extended classical controls (source only)

- Added optional `gp_ucb` (RBF Gaussian-process UCB), `parzen_local` (TPE-style good/bad source-feature kernel density ratio), and `elite_mutation` (elite proposal-context archive and mutation, not a population of globally independently evaluable full designs). Fixed preregistered acquisition hyperparameters; same original native Gym and independently audited feedback as all existing methods.
- Classical proposal admission now excludes refused action/clock pairs until the next evaluated state; no hidden HLS calls, no fabricated measured quantities. CPU tests cover all adaptive policies, source masks, episode isolation and proposal refusal.
- `--extended-controls` enables these additional heldout jobs in the preregistered experiment. Default 40-call smoke and 17,400-call full budget stay unchanged; extended smoke uses 52, extended full uses 21,000 calls without PPO representation ablations.
- Verification pending on the user's workstation. All results remain HLS-only; true global evolutionary and Optuna TPE comparisons would be distinct experiments.

## 2026-12-05 — HW-RL-14 audited episode-boundary continuation (source only)

- Explicit foreground segment execution and continuation at independently audited completed episode boundaries. Restore original training tensors, Adam and CPU Torch RNG; evaluation and classical methods use per-episode seeded streams. An exclusive POSIX runner lock prevents concurrent execution of the same campaign. Each segment requires an exact additional native-call authorization.
- Refuse orphaned case/receipt/checkpoint directories, mid-episode interruptions, changed source/inputs/plan/tool options, mismatched training/evaluation weights, and existing completed summaries. Preserve all original cases and append only after the audited prefix. No automatic native retries or mid-episode resume.
- Complete campaign audit now checks exact episode/case inventory and uses the same original full-E3 evidence gate as Gym before accepting rewards.
- This source change has not passed workstation CPU/native tests. New source-pinned studies only; never resume a historical campaign with changed source. See the runbook.

## 2026-12-05 — HW-RL-13 benchmark catalog and evidence closure (source only)

- Added deterministic parameterized dense and convolutional ONNX task catalog, default 100 distinct training, 20 validation and 20 test structures. Synthetic fixed weights/samples are compiler-optimization fixtures, not trained application networks. Actual source preflight and HLS qualification remain required.
- Journal each completed training episode's policy/optimizer manifest and tensor hashes; audit checkpoint provenance and final native summary. Match native dependency metadata against the preregistered job, including evaluation sampling mode.
- Added read-only experiment evidence export (audited jobs only, raw trial/episode CSVs and matched heldout comparisons). Absent jobs and failed audits remain explicit; no synthetic measurements or cross-task absolute latency averages.
- Workstation tests and native smoke remain pending. See the runbook.

## 2026-12-05 — HW-RL-12 matched experiment launcher (source only)

- Added `untrained_gnn` frozen zero-update, no-checkpoint control; compare it to stochastic trained GNNs under the same seed, source menu and original HLS budget.
- Added real source preflight (local compiler binding, fixed samples, Gym observation shape/mask, one novel source-only preview per task) with zero vendor calls. Refuse changed task input files on load.
- Added create-only preregistered experiment plan and single-job foreground execution with exact job-call authorization, source/manifest revalidation and independent audits of dependencies and results. Smoke reserves test graphs; full protocol requires at least 100 distinct training graphs and all heldout tasks; optional matched PPO representation ablations. Native launch remains opt-in.
- No new workstation or real native results are claimed. See `docs/HARDWARE_EXPERIMENT_RUNBOOK.md`.

## 2026-12-05 — HW-RL-11 classical controls (source only)

- Added `local_adaptive` (25% uniform exploration, best qualified edit-class/clock guided mutation) and `bayes_linear` (within-task Bayesian linear regression with Thompson acquisition over source-legal edits and continuous sampled clocks). Both reset their learned search statistics each episode and use independent seeded NumPy RNGs, no neural checkpoint or Torch requirement of their own.
- All methods use the exact same compiler menu, source novelty admission, original CSim/CSynth and independent audit, native call budget and Gym reward. Acquisition utility is separate from the scientific reward: 0 for audited infeasible, 1 + 10000/(10000 + actual qualified latency_ns) otherwise. No predicted quantity enters a vendor receipt or counts as measured reward. These are local sequential search controls, not population evolutionary, TPE, or global Gaussian-process optimization.
- Heldout classical controls may adapt only from their own same-budget within-episode cases, never from other networks. Frozen GNN parameters remain frozen. Explicit method metadata records this distinction. Audit rejects repeated states/no-ops and over-budget episodes.
- New tests check deterministic proposal sequences, masks, real-feedback gate, resets and no checkpoints. CPU and native verification remain pending.

## 2026-12-05 — HW-RL-10 campaign provenance hardening (source only)

- Rebuild canonical campaign schedule, budget, split and regime/reward fields before native setup and independent replay; reject modified plans.
- Frozen learned evaluation requires a source-matched, algorithm-matched checkpoint declaring actual online updates and original training-task fingerprints. Reject exact ONNX overlap with heldout tasks even if the manifests are separate or task IDs differ. This is conservative declared-cohort checking, not proof of structural independence or optimizer replay; retain the suite's stronger structural split policy.
- Record the original checkpoint manifest and stochastic evaluation mode; independent audit requires the original checkpoint manifest and weight hash. Preserve checkpoint directories and audit from the original working directory (or use absolute checkpoint paths).
- Existing source-pinned studies remain unchanged. CPU tests and original native acceptance are pending; no Vitis calls were made by this patch.

## HW-RL-05H branch handoff — action admission and original-case history (5 Nov 2026)

New unverified source fixes a replay-critical journal issue: `hardware_campaign._trial_record` previously selected `environment.offers[index]` *after* `step()`, when the Gym already exposed the next state's catalog. The runner now stores the real pre-step offer, and fails closed if source-only admission and original audit state hashes disagree. `Gym.preview_action` is pure; train/random policies discard up to 64 no-op/duplicate proposals without spending native calls. Frozen deterministic GNN evaluation uses ranked valid alternatives without sampling. Every accepted trial stores `rejected_source_proposals_before_native` (not Vitis attempts). Rejected sampled source actions are retained in the in-memory training tape: actor-critic/REINFORCE sum the complete rejection+acceptance log probability, and PPO replays that trace for clipped ratios. Only the accepted original native case provides a hardware reward or feasibility label. Scientific interpretation must disclose admission frequencies; no recovered continuation or performance claim is implied.

**Required workstation gate:** `python -m pip install -e '.[rl,onnx]'`, `python -m compileall -q rl_environment tests`, focused `pytest` for hardware gym/agent/campaign/compare/checkpoint, then the full suite. Run a fresh 1-episode ×2 original Vitis smoke per algorithm and separate `--audit` before merge. Existing original Vitis cases are immutable. Automatic interrupted-campaign continuation and native scientific benchmarking are still open.

## HW-RL-05 newer modules and workstation gate (5 Nov 2026)

Further source-only commits added `hardware_compare.py` and
`hardware_checkpoint.py`, plus CPU tests. The former independently
replays two source-matched, full-budget, frozen heldout campaigns
before exporting censored-aware pairs. The latter saves and validates
pickle-free GNN+Adam+torch RNG state at completed episode boundaries.
The campaign runner now writes *both* evaluation-only NPZ policy
checkpoints and separate private training-state NPZ snapshots. There
is **no automatic original-case resume**, and the snapshot cannot
replace the case and episode journal audit. No new native Vitis run
has happened since the user-supplied original HW-RL-04 rejection.

After pulling branch, run:
```bash
python -m pip install --no-deps -e .
python -m compileall -q rl_environment tests
python -m pytest -q \
  tests/test_rl_hardware_agent.py \
  tests/test_rl_hardware_gym.py \
  tests/test_rl_hardware_campaign.py \
  tests/test_rl_hardware_compare.py \
  tests/test_rl_hardware_checkpoint.py \
  tests/test_rl_installed_cli_packaging.py
python -m pytest -q
```
Only after passing, test the *source-only* HW-RL-05 plan example
in `HARDWARE_RL_PAPER_PROTOCOL.md`; then ask for actual native
1×2-call results, independently replay and inspect optimizer
snapshot provenance before a large experiment. Do not claim that
Python syntax balance alone establishes full test success.

---

## HW-RL-05 current branch handoff — 5 November 2026

The user wants to complete the hardware native Gym RL environment
and explore multiple algorithms for a *new* paper. Remain on
`feature/rl-hardware-knobs-environment-20261104`, preserving all
original compiler and prior HLS evidence. User workstation
verified 33 tests after diagnostics revision and an original 6.55 ns
CNN Vitis case with one independently audited negative reward
and GNN gradient; exact failure was HLS-only timing margin
−1.155 ns. Do not claim improvement from a single update.

HW-RL-05 now has `hardware_algorithms.py` and
`hardware_campaign.py` for shared-GNN actor-critic, REINFORCE,
clipped PPO and random, a source-only planned task manifest,
source-revision-pinned opt-in full original HLS episodes, create-only
case evidence and private evaluation-only checkpoints, and read-only
campaign replay. **All new source is unverified on user's workstation.**
Do not launch 100×10 experiments before completing focused/full CPU
tests, source-only manifest plan and a newly authorized 1×2 original
Vitis smoke with independent replay.

Tests: `python -m pytest -q tests/test_rl_hardware_agent.py
tests/test_rl_hardware_campaign.py tests/test_rl_hardware_gym.py
tests/test_rl_installed_cli_packaging.py` then full `pytest -q`.
The installed CLI requires `python -m pip install --no-deps -e .`
after pulling GitHub changes, with PyTorch/ONNX/Gymnasium preinstalled.
Scientific protocol [HARDWARE_RL_PAPER_PROTOCOL.md](HARDWARE_RL_PAPER_PROTOCOL.md)
lists missing features (optimizer-safe resume, novelty-aware action
handling, classical baseline algorithms, paired reports) and prior
work. Incomplete original cases are immutable, not a resumable
or finished campaign. No paper claims from CPU fixture metrics.

---

**2026-11-01 latest contributor-extension remediation:** User's current workstation installed `fpgai-research` editable successfully but `runtime_contract` still identified stale sibling checkout `fpgai_research_rl_native_v8_20261030/src/fpgai_research/toolchains/vitis_hls/package.py` vs current `fpgai_research/src/...`; 739 CPU tests passed. Current main already contains `rl_environment/__init__.py` checkout-first src path bootstrap, explicit `agents/`, `environments/`, `experiments/`, `infrastructure/`, `evaluation/` registry boundaries and expanded `CONTRIBUTING.md`. Added a **fresh subprocess regression** reproducing old checkout in `PYTHONPATH`, demanding `python -m rl_environment.runtime_contract` resolve current local source without Vitis. Completed previously missing [docs/RESEARCH_EXTENSION_ARCHITECTURE.md](../docs/RESEARCH_EXTENSION_ARCHITECTURE.md) and new [docs/COMPILER_OPERATOR_CONTRIBUTION.md](../docs/COMPILER_OPERATOR_CONTRIBUTION.md), describing staged source-stable refactor, DRL algorithm contract, new experimental setups, typed new compiler operators and numeric/HLS validation. Native smoke must NOT start unless source runtime contract passes in actual workstation; use fresh v3 output and independently audit; old partial v2 remains untouched. Full 100×10 training in all L0–L6 remains mandatory; new integration/test changes are unverified on user machine.\n\n**2026-11-01 latest user native L0 smoke problem / source-binding fix:** Workstation at main `6b1e8c6`: `python -m compileall` succeeded, **734 pytest passed**, L0 full stage plan correctly declared 100 × 10, 1090 maximum HLS. Explicit L0 22-case `--smoke` failed **before any Vitis execution** at `post_hls_env.write_vitis_package(... clock_uncertainty_ns=...)`: unexpected keyword. GitHub source `src/fpgai_research/toolchains/vitis_hls/package.py` DOES have keyword on `write_vitis_package`; `pyproject.toml` sets `pytest.pythonpath=["src","."]` while `python -m` does not, so likely stale installed fpgai_research compiled/wheel package was imported in native command. Added `rl_environment/runtime_contract.py` which checks actual compiler module file equals checkout's `src/`, confirms `clock_uncertainty_ns` signature on Tcl and writer, verifies backend function binding and FAILS before native study dir creation. Added `tests/test_gym_native_source_binding.py` for real package writer with explicit uncertainty, old signature detection, stale module path and no study side effects. User should `git pull --ff-only origin main; python -m pip install --no-deps -e .; python -m rl_environment.runtime_contract; python -m pytest -q`. If preflight verified, run **fresh `build/gym_curriculum_L0_smoke_seed111_v3`**; preserve failed `v2` partial directory. This newer code has NOT been tested on user's workstation; do not claim 22 original Vitis cases were audited. See [GYM_CURRICULUM_L0_L6.md](GYM_CURRICULUM_L0_L6.md).\n\n**2026-11-01 latest user request / hard minimum:** User requires **at least 100 episodes ×10 original Vitis HLS evaluations in EACH L0..L6 environment**, even if learning does NOT emerge, and truthful cross-stage analysis. User's last workstation command at main c078203: **716 CPU tests passed**, --plan-all already gave 100×10 for all seven; original `clock_mismatch_probe` observed 911/1009 original XML target differences, examples of 0.001–0.004ns from Vitis 2-decimal XML reporting against policy 3-decimal requested periods; previous `qualification_funnel` categorized 850 rejected as different_reported_target. New source now REQUIRES `curriculum_mode=full`: >=100 training episodes, exactly 10 original source-attested HLS trials per training episode, independently checked in run, `gym_audit`, and `gym_curriculum_report`. Explicit `--smoke` does only 2 train×2 calls plus 9 controls×2 (22 max) and is NEVER accepted as full learning evidence. In L5/L6 NEW curricula clocks are sampled from Beta then canonicalized to 0.01ns before native, as are explicit Tcl uncertainty settings (all stages) to match observed Vitis XML field representation; strict target/uncertainty XML agreement unchanged and OLD 0.001ns studies immutable. `gym_curriculum_report` now writes independent stage 100-episode source-measured reward/feasibility trajectories, `training_learning_curve.csv`, optional PNGs and per-stage trained vs never-trained causal pilot evidence, with `--require-all-seven` completeness. No full new source version CPU or Vitis run has been executed after latest modifications: user must pull, run full suite, inspect 22-call L0 source smoke before first full 100×10. Do NOT report missing qualification as no-learning. Source protocol [GYM_CURRICULUM_L0_L6.md](GYM_CURRICULUM_L0_L6.md).\n\n**1 November 2026 — latest requested restructuring:** Previous beginner source on main had SyntaxError `print(json.dumps(result,, ...))`, now corrected in `rl_environment/gym_study.py` before continuing. User's real 1009-case qualification funnel shows 850 `different_reported_target` Vitis XML target/request mismatches (not missing uncertainty), 65 CSim/numeric/source failures, 9 confirmed schedule failures; new `clock_mismatch_probe` prints exact original source clock pairs without Vitis or rewriting evidence. New [GYM_CURRICULUM_L0_L6.md](GYM_CURRICULUM_L0_L6.md), `curriculum.py`, `gym_curriculum.py`, `gym_curriculum_report.py` implement seven independent easy-to-hard actual Vitis HLS Gym research stages L0 single MatMul/4 knobs, L1 variable single, L2 two-op, L3 unlock tile+II, L4 unlock precision, L5 unlock continuous clock, L6 3/4 op transfer; each 100×10 native train plus val and 8 heldout controls max 1090 per stage. Source task SHA, legal native actions, reward metadata/audit all stage-specific; dense reward for qualified real HLS nanoseconds uses source MatMul/Gemm MAC counts and immutable requested clock, failing still -0.05; original full Gym reward unchanged. No native runs or local CPU verification of THIS revision have been performed. Next: pull, `compileall`, full `pytest`, `gym_curriculum --plan-all`, original `clock_mismatch_probe`. Fix any failing gates before fresh 22-call L0 smoke; independent `gym_audit`, `qualification_funnel`, only if valid HLS cases then L0 full 100×10. Do not run all seven 1090-call campaigns automatically or claim improvement until heldout paired HLS comparisons.\n\n**2026-11-01 newest milestone implementation:** See [BEGINNER_MATMUL_100X10.md](BEGINNER_MATMUL_100X10.md). After user requested easier actual HLS RL, added explicit single MatMul 4–8 widths, distinct val/test width combinations, fixed requested 32 ns, baseline ap_fixed<16,6>, only four operator-local search knobs, exact source+task audit, and **new BEGINNER-ONLY real-Vitis dense reward** from every qualified HLS worst-cycle observation (MACs/(MACs+cycles)); all original general-study rewards and 5-layer compiler features remain unchanged. New HLS package writes `set_clock_uncertainty 8.640`; original invoked script SHA, before+after Tcl hashes and fresh original csynth XML are audited; missing XML uncertainty can be filled ONLY from this explicit trusted source, disagreement fails. Source tests added. **No workstation CPU/native validation performed on the new code**. User must run `git pull --ff-only origin main; python -m pytest -q`, read-only 1009-case qualification funnel with exception category counts, 22-call beginner smoke, independent audit; full 100×10 ONLY if smoke has no timing XML parse errors and >=14/22 valid originals. Existing joint 1000-case training and 24ns 22-call smoke must not be overwritten/deleted. Demonstrate real heldout trained vs untrained qualified best latency, not just rolling reward.\n\n**1 Nov 2026 new beginner RL curriculum (newest):** User explicitly requested remove precision exploration and choose a conservative target clock before a new 100×10 study. New opt-in `--freeze-numeric-format` locks global baseline precision=16 and integer bits=6 in Task/cohort/backend candidate action generation and strict independent audit; disabled mode keeps historical task SHA behavior. `--fixed-clock-ablation-ns 32.000` uses slowest period within bounded 2–32 ns envelope, but **not a verified safe clock** and cannot fix 850 old original HLS timing-XML parsing failures. New proposed protocol [FIXED_CLOCK_NUMERIC_LOCKED_PILOT_100X10.md](FIXED_CLOCK_NUMERIC_LOCKED_PILOT_100X10.md) keeps all other compiler-legal knobs, original latency reward, 100×10 train and same heldout controls. User's previously performed 24 ns 22-call Vitis smoke exited 0 for all calls but is NOT independently audited yet. Before git pull, user may audit smoke at original revision, then run new `qualification_funnel` to see exact exception categories. New source tests / real 32 ns 22-call smoke pending, and do not launch full 1090-call experiment until timing parser cause and new case qualification are established. Do not overwrite original 1000-call learning study or 24ns smoke.\n\n**1 Nov 2026 learning evidence update:** User's 100×10 training diagnostic: 84/1000 qualified (8.4%); first 50 and last 50 both 42/500 feasible; 8/100 episodes had positive within-task latency improvement; mean return -0.4323 first 50 and -0.3948 last 50; raw 8×-positive-weighted BCE-head Brier 0.1920 -> 0.1919, worse than always-negative Brier 0.084. This does NOT prove feasibility or policy learning. The sigmoid was trained under positive-weight=8 BCE; raw sigmoid is NOT an unweighted calibrated feasibility probability. New read-only `gym_learning_diagnostics --output <new>` analytically corrects scores (ideal weighted BCE assumption only), evaluates ROC-AUC/log loss, and plots observed 20-episode rolling curves without HLS. New `gym_checkpoint_probe --study build/gym_100_train_10_hls_seed101_learning_v3 --output <new>` compares **untrained + 10/20/.../90** checkpoints against same 100 logged original HLS candidate outcomes from episodes 91–100, zero Vitis, avoiding training-on-probe-example leakage. Probe measures classifier ranking/calibration only, NOT causal hardware search improvement, and may fail to show learning. Run full CPU tests, original-study `qualification_funnel` (current original case folder exists), diagnostics and probe; independent 90-call heldout trained/untrained continuation is still necessary. Do not modify existing source-pinned study or create a falsely increasing reward curve.\n\n**1 Nov 2026 latest workstation verification:** `gym_partial_audit` returned `INDEPENDENT_INCOMPLETE_CAMPAIGN_NATIVE_CASE_REPLAY_PASSED` for all 1000 original training +9 incomplete frozen validation calls; 85/1009 qualified, 924 rejected; original files modified=0, vendor audit calls=0. `paper_evidence --allow-incomplete` generated 101 episode rows, 1009 trial rows and nine training figures; status intentionally PROVISIONAL. CPU suite 677 passed, **one failed** due Python binary float 7.2010000000000005 not canonicalized before duplicate detection. Source and test now fixed; add `python -m rl_environment.gym_learning_diagnostics --export build/gym_learning_v3_training_provisional` for a no-Vitis numeric summary. Need rerun full CPU suite and dry-run evaluation recovery before spending 90 more source-pinned native HLS calls. Keep original study + original checkpoint unchanged.\n\n**1 Nov 2026 incident / continuation:** The current 100 train ×10 original-Vitis HLS learning_v3 run executed 1000 training cases +9 validation cases, then a deterministic frozen mean-clock repeat crashed at `post_hls_env.step` before validation 10th call. Original root `build/gym_100_train_10_hls_seed101_learning_v3` is INCOMPLETE but contains all 100 completed training episodes and checkpoint `seed_101/checkpoint`; never delete/overwrite. The source fix adds native-free duplicate resolution and stochastic resampling, but changes the Git revision. Recovery: [INTERRUPTED_1000_CALL_RECOVERY.md](INTERRUPTED_1000_CALL_RECOVERY.md). Run CPU suite, `gym_partial_audit` to recheck original 1009 cases without claiming full study completion, `paper_evidence --allow-incomplete` for 100-episode learning curves, then `gym_eval_recovery` dry-run and only 90 source-pinned new native eval calls with trained checkpoint, independently `--audit` and `--report`. Do not rerun 1000 train calls or merge two source commits into a fictitious single uninterrupted audit. New recovery tests and workstation tests are pending.

**Disk constraint from user (31 Oct 2026):** All old native experiment folders were deleted to free disk space. Preserve the earlier audit/output CSVs if available, but do not prescribe a read-only old-case funnel: original HLS cases no longer exist locally. The next gate is CPU tests (older 2 stale failures fixed on main), disk-space preflight, 22-case native smoke, independent audit and only then `qualification_funnel` on that new smoke before committing to 1,090-case study. Never claim the user still has old native case files.\n\n**31 Oct 2026 — current source sprint and next native gate.** Original independently audited pilot `eb4a7991a5ec870f2b543412dc60dde2da237c41`: 107 episodes, 1,070 source-pin replays, 71/1,000 training feasible, five positive improvements, identical original baseline paths and frozen/adaptive sampling confound. The next RL redesign is fully described in [SPRINT_RL_LEARNING_REDESIGN.md](SPRINT_RL_LEARNING_REDESIGN.md). New source adds explicit qualification failures, 30×41 grounded experiment history to the GNN, global/local candidate menu starting at step zero, real-Vitis-label supervised feasibility head (not surrogate reward), fair stochastic frozen arm and independent baseline strategies. The 100-train+1-validation+8-test-arm ×10 protocol now has 109 episodes/max1090 HLS calls. **Code committed but local tests and Vitis smoke NOT run**. Run compileall, focused/full pytest, read-only `qualification_funnel` on the NEW audited smoke and distinct 22-call native smoke + independent audit before the expensive new campaign. Do not overwrite old folders.

# Next-chat handoff — ONLY current Gym graph RL research

**Paper instrumentation upgrade for a FRESH run (31 October 2026):** User agreed to stop the already started native 100-episode study and restart from new clean source. Preserve first experiment directory **untouched**. New `research_metadata.py` stores exact reward formula/optimizer/seed/source SHA and `paper_evidence.py` exports original trial/actions/clock/CSim/resources/timing/reward, completed episodes, policy-gradient actor/critic/entropy/value/advantage/gradient curves and exact source snapshots. `gym_study.py` captures per-update metrics and fixes frozen-test/adaptive-test completed-episode journal; `gym_audit.py` cross-checks. See [PAPER_EVIDENCE_SPEC.md](PAPER_EVIDENCE_SPEC.md). These new changes **NEED local 39-focused/full CPU retest and source-pinned native smoke**; no qualified new paper result is established yet. Fresh output `build/gym_100_train_30_hls_seed101_paper_v2`.


**Current selected profile (31 October 2026):** [EXPERIMENT_100_EPISODES.md](EXPERIMENT_100_EPISODES.md): **100 online training episodes + 1 frozen validation + 6 frozen/adaptive/test-control episodes = 107 total**, maximum **30 original Vitis HLS attempts per episode (3,210 total)**. No 8-hour campaign timer. Optional 28.15s/call historical forecast is only an estimate, not a stop condition. Private checkpoints every 10 completed training episodes and append-only completed-episode progress; no automatic resume. User verified **31/31 focused and 658/658 full** before these new campaign-control changes; retest new code. No new original Gym native experiment has run.


**Later CPU progress (31 October 2026):** At `b59af61`, user's workstation passed 30/31 focused and 657/658 full tests; syntax and the Gym study dry-run were successful. The single failure came from unmasked `Tuple(Discrete(padded_architectures), Box(floating_clock))` sampling. The test now uses `action_space.sample(mask=(obs["action_mask"].astype(np.int8), None))`, verifies sampled slots are valid, and checks that padded slots remain rejected. This last test-only fix is pending workstation verification; no original new native Gym Vitis cases have been executed.\n\n**Latest immediate regression status (31 October 2026):** User workstation at `6a73594`: focused 18 passed / 13 failed, full 645 passed / 13 failed. Twelve cascaded from `gym_env.py` indentation; one stale assertion expected lower-case `legacy clock`. Both were fixed on main; test assumptions about the number of offered architectures were also corrected. **No new green workstation result yet.** GitHub Actions automated CPU job failed with zero steps/runner allocated; this is not a pytest result. Preserve original native HLS evidence; do not start Vitis until source passes focused and full tests.

**Active branch:** `main` in PRIVATE repo `umutcanaltin/fpgai_research`; Gym changes merged through PR #4. The original pre-Gym source-pinned evidence and historical commits are preserved. Continue directly on main, with a clean checkout for any explicitly authorized Vitis run.

## Exact user decisions, in order

1. Build a **Gymnasium-style environment** for optimizing neural-network hardware: **one neural network per episode**, network remains fixed through its hardware search.
2. Use **one shared trainable GNN and one shared DRL policy** for all episodes and variable network depths/hidden dimensions; both per-node embeddings and fixed-sized global embedding.
3. **Train from random initialization in our own Gym environment. There is NO pretrained DRL model, pretraining phase or external policy checkpoint.** Continue online policy updates between episodes; checkpoints are outputs of this same training. Evaluate frozen shared policy and an isolated online-adaptation treatment on unseen tasks.
4. GNN observes **layer identity, layer input/output/hidden dimensions, kernel attributes, graph edges**. Global observation includes available LUT, FF, DSP, BRAM, URAM and max numerical error; dynamic state includes native HLS timing, resource occupancy, numerical error and best candidate. Do not initially feed raw weights, activation distributions, MAC/FLOP statistics.
5. Every agent step proposes **one complete architecture plus a selectable, global HLS target clock period**. Crucially, the new Gym task supplies **no default/desired clock** (`clock_ns=None`): the shared policy generates a learned real-valued **Beta clock** jointly with the architecture, inside source-defined **2–32 ns** safety bounds at **0.001 ns** reproducible precision; no grid and no CLI clock input. Real original HLS reports alone establish feasibility. Never treat a requested period or estimated feasible boundary as measured physical Fmax. Precision can vary if validated; all operator-local legal compiler controls should remain available.
6. **Only optimize estimated whole-network latency in ns:** original Vitis HLS worst-case cycles × **requested period**, qualifying only when original post-CSynth EstimatedClockPeriod ≤ (requested TargetClockPeriod − reported ClockUncertainty), numerical CSim error passes and every estimated resource fits usable FPGA caps. **No reward for low area**—agent can use every available resource.
7. **Vitis HLS CSim and CSynth ONLY. No Vivado, no actual physical Fmax, no surrogate HLS QoR.** Vendor calls explicit, finite, foreground, source-pinned, audited, immutable; reset/reports/tests never invoke tools.
8. **Remove old RL experiments and dated planning docs from the new working branch**, not from immutable historical commits. Keep reusable actual compiler and native HLS report/audit libraries.
9. Research documents, engineering rules, sprints, roadmap and handoff must stay synchronized after each sprint.

## Canonical files

- `rl_environment/RESEARCH_QUESTION.md` — authoritative detailed specification, hypotheses, actions/observations/reward, experiments and feasibility.
- `rl_environment/END_PRODUCT.md` — acceptance definition.
- `rl_environment/ROADMAP.md`, `SPRINTS.md` — engineering sequence and actual status.
- `rl_environment/README.md`, top-level `README.md`, `AGENTS.md` — scope/safety.
- `rl_environment/CHANGELOG.md` — brief source/evidence ledger.

## Already available compiler and old native pilot

- Research compiler: `src/fpgai_research/` (Functional/Architectural/Lowered IR, source generation, CSim, original Vitis, report parsing). Do NOT delete required transitive modules in `src/fpgai_research/experiments/` until dependency review is done; the active old *experiment drivers* outside source are removed.
- Original HLS pilot: `rl_environment/tasks.py`, `cohort.py`, `post_hls_env.py`, `agent.py`, `study.py`, `report.py`, `audit.py`.
- The **retained legacy** `agent.py` uses handcrafted graph aggregates, and legacy `study.py` is cycles-only and now blocked for new native runs. The separate **new** `gym_agent.py` contains learned graph message passing; `gym_env.py` exposes clock actions and `post_hls_env.py` computes timing-gated ns reward. These source changes are unverified and do not constitute experimental evidence. Do not run 100-network old study and claim the new reward.
- Older source-bound real Vitis 16-case audit: 16/16 accepted at cycles-only fixed-clock, 450.353 sec, 2 gradient updates, heldout tie 43 vs 43 cycles. Original source pin `d8bfdcc12a6e5bf9a1b6412c5cba6afbe87d2194`, independent audit `623a0dc30fd9b762524644f90fbc9988ed1d4a59`. Previous workstation full 2,156 tests passed at that audit revision, **not automatically at current Gym branch**.

## Next implementation approach

GYM-01 through GYM-06 now have initial source implementations (`gym_env.py`, `gym_agent.py`, `timing.py`, `reward.py`, `gym_study.py`, plus clock-aware backend). The user's workstation later confirmed the clock-output and restored-helper revision at commit `f83e5ab`: **15 targeted and 642 full tests passed**. The initial timing probe and two tests subsequently **passed** on the user's workstation at `a0f5220` (17/17 focused, 644/644 full). The first actual Vitis HLS 2023.2 report then failed the strict parser with a missing/malformed timing-field error. The parser was extended for the known `UserAssignments/TargetClockPeriod` target location, and **24 targeted plus 651 full tests passed at `dde0ba6`**. The installed Vitis 2023.2 XML was then successfully parsed read-only. Its target 10 ns, estimated 7.664 ns, and uncertainty 2.7 ns imply effective schedule budget 7.3 ns and **negative 0.364 ns margin**; the old raw-target gate falsely qualified the schema. Updated effective-budget parser, native receipt, study log and independent audit now reject such a case; three new tests were added and then passed on workstation. A later learned floating-clock Beta actor with strict 0.001 ns canonicalization is committed but **not workstation-tested yet**. This probe cannot substitute for original native evidence or the separate full `gym_audit.py` replay. New `gym_report.py` is audit-gated; `gym_study.py` supports fixed-clock and no-message-passing comparison runs, with Parzen as a reference heuristic rather than a tuned Bayesian/TPE baseline. First run targeted and full tests, fix all failures, validate native HLS XML timing grammar against installed Vitis, and only then run an explicitly authorized small source-pinned native smoke and read-only `gym_audit.py`. Record all native evidence and full-case independent audit before publishing findings.

## Repo/build discipline

Read current Git SHA and branch, check connected GitHub state, verify no vendor processes launched implicitly, run CPU and whole active suite locally before claiming success. Work on main as requested. Do not change old named branches, original experiments' private receipts, Git history or repository visibility. No automatic GitHub Actions. No license decision or public release without rights approval.

## Test & status note

The older 2,156-test repo includes many historical paper/Vivado controllers. The newly focused Gym branch removes those legacy experiment drivers/docs/tests; its active test suite and current package must be verified anew. If any imports fail, fix or restore required compiler support dependencies on the new branch, not by silently reviving the old scientific objectives.

## Exact user goal

Produce a scientific study showing whether a **single online-trained-from-scratch shared graph RL agent** learns a transferable **HLS-estimated, timing-feasible, whole-network latency minimization** search strategy over different neural networks. Compute area as hard feasibility, not objective. Compare against matched real Vitis HLS search baselines. Stay inside post-HLS, never Vivado.

## Structural cleanup verification

Current Gym branch removed 410 obsolete files in commit `5d9750a4cc1f8a2f3d544b8222587bb3a8234b03`; historic Git commits and branches remain recoverable. 46 core modules survived the initial cleanup; one Phi-oracle test was restored and two new modules added, now 49 test modules total. All `experiments/`, old `paper/` and `results/` top-level directories were removed from this branch. Remaining `src/fpgai_research/experiments/` modules are internal compiler/toolchain compatibility dependencies and must undergo a separate import dependency audit before further pruning. New worktree must run a full current-branch test suite; do not reuse historic 2,156-test claim as current CI.

## New Gym validation and experimental entrypoints

The source implementation has **not** been verified on the research workstation.
Run this from a clean checkout of `main` with the intended Vitis-capable Python venv:

```bash
git pull --ff-only origin main
python -m pip install -e '.[test-rl]'
python -m pytest -q tests/test_gym_graph_hls_contract.py tests/test_online_post_hls_env.py
python -m pytest -q
python -m rl_environment.gym_study --train-networks 2 --validation-networks 1 \
  --test-networks 1 --calls-per-network 3 
```

The last command is a **plan-only dry run**, requiring zero Vitis tools.
Only after tests pass and the local installed Vitis CSynth XML timing schema has
been checked may the owner explicitly run an original native pilot:

```bash
python -m rl_environment.gym_study --train-networks 2 --validation-networks 1 \
  --test-networks 1 --calls-per-network 3 --clock-action-domain-ns 3 4 5 6 8 10 12 16 \
  --output build/gym_native_smoke_v1 --execute-native \
  --max-total-vitis-calls 27 --vitis-executable vitis_hls
python -m rl_environment.gym_audit --study build/gym_native_smoke_v1
python -m rl_environment.gym_report --study build/gym_native_smoke_v1 \
  --output build/gym_native_smoke_report_v1
```

Every native output location must be new and is immutable. A failed/ambiguous
Vitis timing report is **not** qualified. If tests or a native timing gate fail,
stop and fix the issue before scaling. For controls use the same call budgets
and seeds in separate new folders: `--fixed-clock-ablation-ns 10` for an intentional fixed-clock and
`--no-message-passing` for graph-message-passing ablation. The Parzen search
method is a reference heuristic, not an independently tuned Bayesian/TPE
method. No automatic vendor CI or full scientific experiment has run.

