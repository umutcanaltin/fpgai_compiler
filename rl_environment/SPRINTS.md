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

## HW-RL-09 — reward and reusable scenario source protocols (2026-11-05; CPU/native gates pending)

**Implemented:** \`--reward-mode best_improvement|dense_latency\`; \`--reward-reference-ns\` (default 10000); independent original HLS reward recomputation and private checkpoint provenance. The legacy original per-step native penalty and reward are unchanged unless the operator explicitly selects the alternative. Invalid/partial Vitis evidence is not negative training data.

**Implemented:** \`fpgai-rl-hardware-suite\` consumes a single immutable tasks/v1 source manifest with train/validation/test tasks, enforces default structure-disjoint holdouts, emits all three full split manifests and create-only available source-only scenario manifests. Missing combinations are recorded as unavailable. A deterministic six-network example generator supports the first proof-of-planning demonstrations. Validation/test policy updates are forbidden by source contract.

**Required acceptance before science:** compileall, focused and full pytest on the new source, source-only example generator and suite CLI check, reward profile tests, new original Vitis smoke under a fresh directory for any newly executed reward protocol, separate independent audit, then multi-seed matched training plus frozen evaluation. No claim of trained success, generalization, physical routed timing or benchmark completeness from these source changes alone.

## HW-RL-08 — trainable infeasibility and graph-family research questions (source only)

- Source-legal actions can choose too many DSPs or fail scheduling; these are real HLS observations with original `-0.05` penalty. Never change the timing target or resource caps just to make random samples feasible.
- Distinguish one exact network (`same`) from several structurally distinct networks of one type (`family`), mixed structures (`general`) and heterogeneous operator families (`cross_family`).
- The GNN sees graph structure, target clock, resources and audited previous trials; when clocks are searchable it chooses the target period too. Same-family and cross-family distinctions are based on source-derived ONNX operator categories, not arbitrary file names or different weights.
- Keep original task samples, exact Vitis call accounting, independent replay, negative outcomes and output directories immutable. Hold out model bytes *and* structural families where applicable before claiming cross-family generalization.
- Next gates: new source CPU regression, source-only family/cross-family plans, a genuinely supported cross-family ONNX task manifest (per-model sample geometry), and independent original Vitis audits. No new original Vitis results yet.

## HW-RL-06 — network and clock regime factorization (2026-11-05; source only)

**Implemented on RL feature branch; workstation tests/new source-native audits pending.**
The study runner now allows `--network-regime same|general|auto` and
`--clock-regime fixed|task_fixed|search`. The six explicitly labeled
combinations share one original Vitis Gym and strict compiler source checks.
General means two or more genuinely distinct ONNX computational-graph/shape
fingerprints (not just different weights). The `auto` default exists only
for backward compatibility, and does not establish structural generalization.
Fixed modes remove clock-only options and clock Beta latent/gradient, and
task-fixed mode conditions on per-task unchanged timing targets. The campaign
and independent replay keep regime metadata. The pre-existing native and CPU
results are pinned to older source commits; do not report new-source results
until user workstation verification succeeds. See
[environment regimes](docs/HARDWARE_REGIMES.md) and
`tests/test_rl_hardware_regimes.py`.

**Required gates:** CPU compile/package/targeted/full tests, six source-only
plans, each method's actual native budget authorization, original HLS evidence,
independent replay, distinct graph-family heldout experiments, and matched
multi-seed baselines. No automatic interrupted-training resume exists.

## HW-RL-05H — source identity and novelty safety (source committed, CPU gate pending)

- [x] Capture the exact pre-step source action in the immutable trial journal (do not use post-step `offers`).
- [x] Reuse `Gym.preview_action` for both source-only admission and native-step validation; no vendor call for no-op/visited state.
- [x] Bounded source-only rejection/retry for stochastic agents and uniform random; no fabricated reward.
- [x] Deterministic frozen GNN ranking over source actions and their own conditional clock means, with novelty fallback and explicit rejection counts.
- [x] CPU regression source tests added, including a PPO whole-admission-trace likelihood check.
- [x] Preserve rejected stochastic proposals in policy score-function likelihood; re-evaluate their full likelihood for PPO rather than assuming an unconditioned accepted action.
- [ ] Actual workstation targeted/full regression and installed CLI.
- [ ] Real per-algorithm original Vitis multi-step smoke, separate independent audit and complete-budget trace.
- [ ] Source-revision and journal reconciled crash-safe continuation; no automatic resume until this passes.
- [ ] Additional evolutionary/Bayesian baselines and multi-seed, disjoint-network evidence.

# HW-RL-05 — Multi-network online research and new algorithms (5 Nov 2026)

**Current branch:** `feature/rl-hardware-knobs-environment-20261104`.
**Workstation verified predecessor:** 33 targeted tests passed after
HW-RL-04 diagnostics patch; one true Vitis CNN case at 6.55 ns
original-native-rejected **only** for scheduling margin −1.155 ns,
with one re-audited gradient. No GNN learning superiority established.

| Sprint | GitHub implementation | Workstation gate |
|---|---|---|
| HW-RL-05A | Shared GNN method registry: one-step actor-critic, REINFORCE with value baseline, PPO-Clip, independent random | **PENDING** new algorithm CPU tests; one isolated native smoke/method |
| HW-RL-05B | Bounded multi-task plan/runner, disjoint task manifest, explicit original Vitis call cap, create-only cases, per-episode journal, evaluation-only checkpoints | **PENDING** source-only CLI and full CPU suite |
| HW-RL-05C | Read-only complete native campaign audit reproducing original source/task/reward, cases, episode summaries | **PENDING** original 2-case replay and negative tamper tests |
| HW-RL-05D | Frozen heldout/paired random/no-GNN comparisons, censoring-aware scientific report | **SOURCE IMPLEMENTED**, `hardware_compare.py` verifies original native source, exact paired tasks, seed, call budgets and censoring; pending CPU/native audit |
| HW-RL-05E | Private tensor-only Adam+torch RNG snapshots after completed episodes | **SOURCE IMPLEMENTED** under `training_state/`; CPU gate pending; **automatic interrupted-case resume NOT IMPLEMENTED** |
| HW-RL-05F | Evolution/TPE, fixed-clock ablations and prospective 3-seed transfer benchmark | **NOT IMPLEMENTED** methods/data; no native campaign |
| HW-RL-05G | Manuscript: falsifiable RQs, prior work, data/figures, actual effect sizes | **PROTOCOL ONLY**; results not available |

The source now supports up to 30 explicit Vitis evaluations per episode
and one shared policy across successive network episodes in the same
process. Policy gradients only observe matching independently replayed
original Vitis cases. REINFORCE/PPO buffer already-audited labels and
update at episode end; PPO optimizer epochs invoke no vendor programs.
Every output root is new; no historical native folder is mutated.
Default CLI is source-only and never launches Vitis. An incomplete
campaign remains provisional, not a completed result. The original
one-step HW-RL-04 experiment did **not** save optimizer or checkpoint
state. Read [paper protocol](HARDWARE_RL_PAPER_PROTOCOL.md).

**Next:** install editable, run new focused tests + full regression,
build a single-network one-task manifest, verify a zero-Vitis plan,
then explicitly authorize a *fresh* 1 episode × 2 real Vitis calls
and replay all original source receipts before any larger run.

---

## HW-RL-04 first original-Vitis one-gradient smoke — 2026-11-05

User workstation verified PyTorch and Gymnasium 1.4.0; 40 focused
tests passed after the dependency patch. Source-only shared-GNN preview
selected clock-only index 0 and 16.85 ns (no vendor call, no update).
The first explicit seed-101 single Vitis native call on the
`cnn_pool_dense` source then completed in 31 seconds with exit 0,
one independently replayed original E3 audit and one online gradient
update. The sampled joint action edited operator-5 tile to
`(1,4,27)` at requested clock `6.55 ns`. This particular
architecture did **not** qualify: reward `-0.05`,
`hls_estimated_latency_ns=null`. The exact rejection gates
are stored in the user's immutable
`build/rl_hw04_cnn_agent_native_seed101_01/episode_000000/step_0000.json`;
they have **not yet been supplied to this repository**. Do not assert
a timing or resource failure without inspecting them. No
`--checkpoint` was specified, so the update was not persisted for
future episodes. The one-step budget legitimately set `truncated=true`.

Added a source-only CLI diagnostics passthrough to surface the
original independent audit's gate failures, CSim, raw cycles, timing
and resource evidence in the output **without recomputing or relaxing
any gate**. Also report whether private trained weights were saved.
New patch/tests are pending local workstation verification.
The next gate is read-only inspection of the existing case; only
then plan a prospective multi-task online-training and matched
heldout comparison (HW-RL-05) with proper checkpoint provenance.

---

## HW-RL-04 dependency/runtime gate — 2026-11-05

The user confirmed 2,033 full CPU tests passed (18 skipped), and 25
focused passed (2 skipped) on the hardware agent feature branch, but
`fpgai-rl-hardware-agent` stopped at runtime because PyTorch was absent.
The workstation used `pip install --no-deps -e .`, which intentionally
skips the already-declared `rl` extra. Add a fail-early install message,
a non-skipped missing-dependency regression, and exact workstation
`pip install -e '.[rl,onnx]'` instructions. The GitHub patch is not a
workstation PyTorch installation; new GNN source preview, targeted
PyTorch tests and a first native gradient remain **unverified** until
the user runs them. No old source-pinned native artifacts are touched.

---

# HW-RL-04 shared hardware GNN actor–critic — 2026-11-05

The user verified the original HW-RL-03 Gym-native flow: **2,032 CPU
tests passed**, **17 skipped**, 160 source-legal actions and one qualified
Vitis case at 15 ns with 646 cycles, 9,690 ns HLS-estimated latency,
+0.105 ns scheduling margin and −0.005 first-qualified reward.

The isolated HW-RL-04 implementation reuses the historical directed
message-passing primitive but adapts it to the new typed tensor/operator
graph. Exact action target indices and up to 30 previous real audited
trial rows are now in the Gym observation. The shared actor has a
compiler-masked categorical edit head, conditional Beta clock output,
critic and feasibility auxiliary; gradient updates require the exact
live Gym case/reward and fresh independent source-attested audit.
Default CLI is source-only. All new CPU tests, installed CLI smoke and
single original native-agent step remain **pending workstation run**.

[Research question, evidence gates and commands](HARDWARE_ACTION_SPACE.md)

---

# HW-RL-03 native Gymnasium environment — 2026-11-04

The user's native HW-RL-02 CNN baseline at 14 ns has **qualified**
original-HLS estimated latency of 9,044 ns (646 cycles). Its 7 ps
effective-scheduling margin does not prove robust physical timing.
The independent read-only audit reproduced the result; the earlier
10 ns run was genuinely infeasible. Both original cases are preserved.

New isolated HW-RL-03 source introduces a bounded variable-size graph
Gym with typed architecture-choice masks, model-global numeric actions,
continuous requested-clock head, one immutable new original Vitis case
per authorized native step, exact source/sample/evidence replay and
the existing latency-only reward. Default preview is read-only.
**New tests and original Gym-native smoke remain pending**. No
existing GNN weights, old paper cases or native reward definitions
were rewritten.

[HW-RL-03 scope and commands](HARDWARE_ACTION_SPACE.md)

---

# HW-RL-02 source-bound native HLS evaluation — 2026-11-04

The user's installed CLI now successfully runs outside the repository
and inspected an eight-operator Conv→Pool→Conv→Dense ONNX model with
zero native calls. The new optional
`rl_environment.hardware_native` backend and
`fpgai-rl-hardware-native` CLI reuse the existing Vitis HLS package,
vendor runner, numerical CSim, source/evidence parser and strict
effective-clock timing checks for this exact operator-level RL design
state. Tests include negative tampering, fake vendor receipts, missing
XML, unknown metrics, missing samples, original-case preservation, and
opt-in native execution.

**Status: new HW-RL-02 code is not yet tested on the workstation; no
new real Vitis cases have been launched.** Native original call requires
explicit opt-in, verified resource budgets, fixed float32 sample cohort,
and fresh immutable output. See
[hardware action space and one-shot smoke plan](HARDWARE_ACTION_SPACE.md).

---

# RL interface development resumed — 2026-11-04 (new feature branch)

User explicitly authorized work on RL readiness and full **implemented**
hardware knob classes. Work only on
`feature/rl-hardware-knobs-environment-20261104` while source changes are
reviewed and tested. The **2026-11-01 freeze below is historical**; it
continues to protect prior original native case folders, old agents,
unbroken experiment methods, policy weights and evidence, not this new
source-only hardware-action adapter.

[New source-backed hardware-action sprint](HARDWARE_ACTION_SPACE.md):
HW-RL-01 covers eight existing compiler `ArchitectureRequest` fields,
model-global numeric type, per-Conv/MatMul/Gemm mapping, bounded candidate
enumeration/source masks, variable-size weight-private graph observations
and continuous requested-clock actions. Source-only code/tests are
implemented but **not yet workstation-verified**; no Vitis, Vivado or
training initiated. HW-RL-02 must bind the exact action state to original,
qualified, independently replayable Vitis HLS evaluation before a
reward-returning Gym `step` or online-learning campaign is allowed.

---

# RL development freeze — 2026-11-01

**Status: FROZEN for further RL development and new RL experiments.** Primary research priority is now the [new FPGAI compiler-IR paper](../paper/compiler_ir/README.md) and its [implementation sprints](../paper/compiler_ir/SPRINTS.md). Do **not** implement PPO/A2C/REINFORCE/SAC, broaden stages, alter Gym reward/agents/auditor, or start additional RL native campaigns during this freeze. The existing RL sprint history below remains **backlog only**, not an active commitment.

**Exception for the already-started L0 study:** the user's L0 graph-actor-critic smoke at source `5221094af585bd501e842deca94d19c2289bb628` completed 22/22 qualified cases with a passing independent audit; the user's already-running full L0 study (if still in progress) may finish unchanged and receive its read-only independent audit and evidence export. Do **not** stop it, change its source, pull remote `main` in that running workstation checkout, relabel earlier runs, or initiate any new RL experiment. Results of this old source-pinned L0 run are **not** results for the new compiler-IR paper. This administrative freeze changes no executable code.

---

**2026-11-01 guarded first-native experiment launcher:** Added `rl_environment/paper_campaign.py` with source-only default planning, explicit original-Vitis 22-call L0 smoke, strict independent original-case audit and read-only qualification funnel, and an automatically enforced same-source/seed/stage/algorithm smoke gate (exactly 22 original calls, >=14 qualified, zero timing parse exceptions) before optional 1,090-call L0 full campaign. New `tests/test_paper_campaign.py` covers dry-run, invalid IDs, smoke threshold, exact native budget and create-only output. Exact PC commands in [paper/rl_experiments/RUNBOOK.md](../paper/rl_experiments/RUNBOOK.md). The user's 757 CPU tests were for the **previous** `ca0b338` revision; this new launcher/tests are committed but NOT tested on their PC and no licensed HLS experiment has been run. Do not mix scientific algorithm changes into source-pinned campaign once started; PPO etc still pending real implementation and algorithm-aware independent-audit support.\n\n# Paper DRL comparison implementation sprints — 2026-11-01

Scope: implement and validate on source/CPU first; run **original licensed Vitis HLS only later on the user's PC**. Never mark an agent implemented solely for documentation or a registry name. Historical experiments/checkpoints are immutable.

| Sprint | Deliverable | Acceptance gate | Status |
| --- | --- | --- | --- |
| PAPER-01 | Audit baseline source binding, L0–L6 curriculum plan, agent registry and existing paper report path | Local source contract, 747 CPU tests (user reported), no Vitis during inspection | Existing source verified on user's PC |
| PAPER-02 | Protocol, fixed comparison matrix, immutable experiment IDs, matched seeds/tasks, native compile budget and manifest validation | CPU tests for duplicate IDs/seeds, invalid stages/agents/budgets; zero vendor calls | Source manifest planner and tests committed; workstation tests pending |
| PAPER-03 | Structured candidate-agent developer space, stable policy API, real paper template | Candidate agents not advertised as runnable | Documentation implemented |
| AGENT-01 | Graph PPO: joint masked architecture + Beta clock actor, true clipped loss, critic, entropy, checkpoint serialization | CPU gradient/checkpoint/action-mask tests, frozen evaluation, smoke with original HLS | Pending implementation |
| AGENT-02 | Graph A2C: shared GNN, policy/value losses and source-only verification | Same acceptance gates | Pending implementation |
| AGENT-03 | Graph REINFORCE: baseline and online learning without future reward leakage | Same acceptance gates | Pending implementation |
| AGENT-04 | Hybrid Graph SAC feasibility study, discrete/continuous masked policy and replay legality; only implement if justified by interaction cost | Explicit off-policy protocol and CPU tests before registration | Research design pending |
| ENV-01 | Finish stable agents/environments/experiments/infrastructure/evaluation module migration; compatibility wrappers | Full import regression, untouched source-pin/audit APIs | Pending |
| ENV-02 | New operator integration contract and full reference/CSim/HLS tests before inclusion in Gym tasks | Fail-closed unsupported operators, consistent old task SHA | Pending |
| PAPER-04 | Independent per-agent source-audit, paired heldout tables, confidence intervals, qualification funnels, reproducible figure export | No placeholders interpreted as results; no cherry-picking failures | Pending |
| PAPER-05 | Stage-by-stage L0–L6 source-only regression and original-native 22-call L0 smoke | Fully audited qualifying smoke and threshold gate | Guarded L0 launcher and CPU-only gate tests committed; workstation verification and original HLS pending |
| PAPER-06 | Full source-pinned comparisons: >=100 train episodes × exactly 10 real HLS calls **per stage/algorithm/seed** + matched heldout | Immutable original receipts, independent audit, negative-result disclosure | Pending native PC |
| PAPER-07 | Ablations message passing, trial history, classifier, fixed vs learned clock and L6 depth transfer | Each has separately versioned protocol and stable splits | Pending |
| PAPER-08 | Freeze paper methods/results and IP/security release checklist | All claims sourced to audited real HLS, no post-route Fmax claims | Pending |

Implementation order: PAPER-02/03 → AGENT-01 → AGENT-02/03 → ENV-01/02 → PAPER-04 → PAPER-05/06 on licensed workstation → PAPER-07/08. A full combinatorial L0–L6 × algorithms × multiseed campaign can require tens of thousands of licensed syntheses; never start automatically or claim feasible scheduling without user authorization.

Read [paper experiment protocol](../paper/rl_experiments/README.md) and [experiment matrix](../paper/rl_experiments/EXPERIMENT_MATRIX.md). Use `python -m rl_environment.paper_comparison --help` for CPU-only matrix manifest generation once implemented. Historical L0–L6 contracts and 100×10 source audit remain authoritative.

---

**2026-11-01 installed-vs-checkout native-Gym import remediation:** L0 100×10 plan and 734 CPU suite passed at prior revision, but first live L0 smoke failed with `write_vitis_package unexpected keyword clock_uncertainty_ns` despite source function already supporting it. Pytest injects source checkout with `pythonpath=["src","."]`, whereas `python -m` may import stale site-packages. New pre-native `verify_local_compiler_package()` ensures source-bound writer/Tcl and throws actionable editable-install guidance BEFORE creating an immutable study. New no-Vitis actual-package integration regression and source-binding tests. Required `python -m pip install --no-deps -e .`; verification `python -m rl_environment.runtime_contract`; rerun CPU tests and fresh L0 22-case source-audited smoke `v3`. Keep `v2` partial as evidence; no changes to source-recorded old cases.\n\n**2026-11-01 100-minimum-every-Gym-stage research gate:** User confirmed 716 CPU tests passed on c078203, all plans had 100×10. Requested all seven L0..L6 complete at least 100 episodes even when no learning. Enforced >=100×10 in plan, actual native progress/journal audit and final stage reporter, not just defaults. Preserved separate explicitly labeled 2×2/22-call `--smoke`. Fixed prospective L5/L6 0.01ns action clock quantization and 0.01ns explicit uncertainty Tcl to match Vitis original XML target/uncertainty precision; 911 original clock mismatch discrepancies (most only millips) are read-only historical evidence and are NOT retroactively edited. Added per-stage actual original HLS reward and feasibility CSV/PNG curves, all-seven completeness flag and three scientifically cautious learning-evidence statuses. Full local tests and L0 original 22-case smoke/audit pending after latest source revision. Seven complete stages require 7000 source HLS train calls plus up to 630 heldout controls.\n\n**2026-11-01 structured research curriculum sprint implemented in source (workstation verification pending):** Fix duplicate comma SyntaxError in `gym_study.py`. Add immutable stages L0..L6, from single small MatMul/four knobs, variable widths, 2-op, tiling/II, numeric choice, continuous clock and deep 3/4-op transfer; per-stage source hashed task cohort, allowable knob mask, stage-specific real-HLS dense nanosecond reward and audited native studies. Source-only `--list-stages`, `--plan-all`; no automatic native run or pretrained weights between stages. Add exact read-only requested/XML clock target diagnosis for 850 old mismatches. Add independent stage scorecards of all heldout feasibility and paired trained-vs-untrained HLS latency (missing qualifying pairs = no speedup). Full science/control details [GYM_CURRICULUM_L0_L6.md](GYM_CURRICULUM_L0_L6.md). Pending: local tests, inspect real mismatch magnitudes, fresh 22-call L0 native smoke+audit, then L0 100×10; never weaken time/source/numeric gates or claim proven learning.\n\n**2026-11-01 beginner evidence sprint:** User chose easier original-Vitis 100×10. Completed SOURCE IMPLEMENTATION (workstation validation pending): opt-in one MatMul with small repeated widths and never-seen heldout widths; lock 32ns/16,6 numeric, search only PE/SIMD/parallelism/reuse; source-attested explicit 8.640ns Tcl uncertainty (new cases only), XML target/estimate hash validated, fail closed on mismatch; beginner-only real-HLS qualified dense reward MACs/(MACs+HLS cycles), normal full-study best-improvement reward unchanged; independent paper metadata and replay audit plus source-only regression tests. New [BEGINNER_MATMUL_100X10.md](BEGINNER_MATMUL_100X10.md) hard gates: full CPU suite, timing root-cause category diagnosis, 22 original calls and strict independent audit, no invalid timing XML, >=14/22 qualified, then and only then 100 train ×10. Old incomplete and 24ns smoke preserved. Cannot promise 100-episode positive learning curve; judge trained vs untrained on heldout native HLS measurements.\n\n**2026-11-01 LR-easy sprint:** Implemented optional global numeric lock `--freeze-numeric-format` fixing 16 total and 6 integer bits, using user-requested conservative clock `--fixed-clock-ablation-ns 32.000`; catalog-based global precision/integer mutation disabled without changing full product/default 5-layer search or HLS compiler domain. Campaign source Task SHA opt-in, independent auditor and read-only gate funnel record/reconstruct exact configuration. Dedicated source-pinned experiment [FIXED_CLOCK_NUMERIC_LOCKED_PILOT_100X10.md](FIXED_CLOCK_NUMERIC_LOCKED_PILOT_100X10.md) is prospective, with first-gate 22 actual HLS calls and full 100×10 only after audit; 850/1009 old cases failed strict XML timing parser, so source evidence must be investigated. Existing 24ns smoke 22/22 Vitis exit=0 is NOT qualification.\n\n**2026-11-01 Learning-evidence sprint:** Diagnosed 100×10 HLS: 84 feasible/1000, identical first and second-half feasibility, 8 positive improvement episodes, and poor RAW Brier score explained partly by 8× positive-weighted BCE sigmoid. Implemented source-only ideal-weight correction/ROC-AUC and honest rolling paper visuals; plus checkpoint fixed-future 100-original-HLS-action observational feasibility probe (checkpoint 0..90, original cases 91..100, no Vitis). Full `gym_learning_diagnostics` and `gym_checkpoint_probe` CPU tests pending workstation verification. **Do not substitute a smoothed curve for demonstrated improvement**; use current study `qualification_funnel` to identify primary rejection gates; do not redesign latency-only reward before checking true source failures. Full causal comparison remains separate trained/untrained 90 native heldout calls from interrupted original checkpoint.\n\n**1 Nov 2026 urgent incident recovery sprint:** Complete training was successful for all 1000 original calls, but frozen validation crashed after 9 original calls from repeated architecture + canonical clock. Added duplicate-free action selection without altering latency-only reward; source-pinned incomplete-campaign 1009-case audit, create-only provisional paper curves, checkpoint-verified **90-call** separate heldout evaluation and independent audit/report. Source and method revision must be explicitly distinguished. Full instructions: [INTERRUPTED_1000_CALL_RECOVERY.md](INTERRUPTED_1000_CALL_RECOVERY.md). CPU/native recovery test suite on user's workstation is still pending; **do not rerun full training**.

**New sprint LR-1 to LR-4, source implementation committed (unverified):** fine-grained source/CSim/worst-cycles/resource/timing rejection diagnostics; read-only diagnostic on the NEW smoke (old source directories deleted); GNN policy attention over 30 source-grounded original trial steps; initial compiler-legal global and local offers; supervised original-HLS feasibility auxiliary (BCE weight .2, positive weight 8, action-prior weight .5); independent baseline RNG/fallback; stochastic frozen vs stochastic online-adaptive heldout comparison; paper CSV/curve updates, source-hash audit and tests. **Pilot remains immutable**, new 100 training+9 validation/test controls×10 =1090 maximum native calls. Full details [SPRINT_RL_LEARNING_REDESIGN.md](SPRINT_RL_LEARNING_REDESIGN.md). Must run all workstation CPU tests and disk budget, audit 22-call native smoke and use its fresh rejection receipts, then launch new source-pinned campaign. No assistant native tests have run.

# Sprint ledger — FPGAI Gym graph RL only

**Latest user confirmation:** 31 focused and 658 full CPU tests passed at `0cc2a22`, followed by explicit start of an original native 100-training-episode campaign. The user agreed to **stop and restart** so the paper study can capture new per-update diagnostics and source-pinned reward/optimizer metadata. New `research_metadata.py`, `paper_evidence.py`, native per-step metrics, frozen/adaptive completed-episode journal fix and extended independent audit are source-committed but **NOT YET workstation-tested or native-audited**. Preserve the first source-pinned run untouched; restart into `build/gym_100_train_30_hls_seed101_paper_v2` only after tests and a fresh small native smoke. See [PAPER_EVIDENCE_SPEC.md](PAPER_EVIDENCE_SPEC.md).


Last reconciled: **31 October 2026** on **main**. **User workstation has now passed 31/31 focused and 658/658 full tests at `0cc2a22`, including the working floating-clock dry-run and Vitis 2023.2 timing schema. Selected run is 100 training episodes + seven validation/test/control episodes, 30 original HLS attempts maximum per episode, 3,210 total planned maximum, and NO global duration stop. New plan-limit, private checkpoint/journal and audit changes are not yet workstation tested.** **Newest workstation gate at `b59af61`: 30/31 focused pass, 657/658 full pass, syntax compile and dry-run plan succeeded. Exactly one failing test sampled a padded architecture slot without an action mask. The test now uses Gymnasium masked Tuple sampling (mask applies to architecture, not the floating clock), and checks fail-closed behavior for padded slots. Changes are committed but pending workstation verification; native Vitis Gym study remains unexecuted.** **After the trainable floating-clock refactor, the user's workstation reported 18/31 focused pass and 645/658 full pass (13 failures), traced to one `gym_env.py` indentation typo and a stale case-sensitive test expectation. Both are corrected on main; additional architecture-menu test assertions were repaired. Latest changes have not passed a subsequent workstation pytest run. A CPU-only GitHub Actions workflow was added but failed before a runner/steps were allocated, so it cannot be counted as test evidence.** The user's workstation verified **24/24 focused and 651/651 full tests passing** at `dde0ba6`. The read-only original Vitis HLS **2023.2** CSynth probe then successfully parsed target 10 ns, estimate 7.664 ns and uncertainty 2.7 ns. AMD UG1399 defines effective scheduling period = 10 − 2.7 = **7.3 ns**, so the reported estimate **misses timing by 0.364 ns**: the previous parser's `feasible=true` was overly permissive. The effective-budget code, receipt/replay auditing and three tests then passed on the workstation; the newer 0.001-ns learned-clock actor, Gym action interface and associated tests are **NOT YET WORKSTATION TESTED**. No new native Gym HLS study has executed.

| Sprint | Current status | Remaining work |
|---|---|---|
| GYM-00 Specifications/cleanup | **CPU gate passed 651/651** at `dde0ba6`; Phi oracle and import guard restored | Rerun after strict HLS-margin patch |
| GYM-01 Gymnasium task/observation | 30/31 focused tests passed at `b59af61`; remaining masked-slot sampling test corrected, **not yet rerun** | Rerun 31 focused and 658 full, then Gym checker and native HLS boundary |
| GYM-02 Shared GNN | Source implemented in `gym_agent.py`; **unverified** | Gradient and heldout-size regression tests |
| GYM-03 Action + clock | RL clock output-only; source now includes learned architecture-conditioned **floating Beta clock policy**, 0.001 ns precision, 2–32 ns internal safety bounds, no clock grid; **new source/tests unverified** | Rerun focused/full tests; verify actual joint-gradient and original floating-clock Tcl/CSynth audit |
| GYM-04 HLS timing feasibility | **Actual Vitis 2023.2 XML layout verified** on workstation, but effective scheduling-budget correction was necessary (10−2.7=7.3 ns < 7.664 ns estimated). Strict parser and audit changes added, unverified | Rerun focused/full CPU tests, repeat real-case probe (now must return feasibility false), then original source-pinned native HLS |
| GYM-05 HLS-ns latency reward | Source implemented, fixture tests added; **unverified** | Test latency reversals and re-audit actual native cases |
| GYM-06 Online from-scratch trainer | Shared online actor CPU-verified at `0cc2a22`; latest 100-episode hard cap and every-10-episode private checkpoint/journal changes **unverified** | Retest CPU suite, run 1–2 episode original Vitis smoke, then 100 train + 7 evaluation/control episodes |
| GYM-07 New original Vitis smoke | **NOT EXECUTED** under new contract | New source-pinned, timed, clock-varying, separately audited Vitis cases |
| GYM-08 Generalization and adaptation | **NOT EXECUTED** | Holdout tests, frozen versus from-same-checkpoint online adaptation |
| GYM-09 Baselines and ablations | Random, greedy, evolutionary and *Parzen-reference* code added, **not yet executed** | Full independently tuned Bayesian/TPE remains; fixed-clock and no-message-passing source ablations were added but have not been tested or executed |
| GYM-10 Paper/evidence | New full step/action/clock/CSim/resource/timing/reward/loss/entropy/gradient source-pinned logging, create-only evidence exporter and graph outputs **implemented in source but unverified** | CPU gate, new native smoke and independent audit, pilot learning curves; multi-seed heldout comparisons required for paper claims |
| GYM-11 Public release | **BLOCKED** | Institutional/IP rights, license, history secrets/weights audit, authorization |

## Verified historical native engineering evidence — archived, not current hypothesis

- Original source SHA `d8bfdcc12a6e5bf9a1b6412c5cba6afbe87d2194`; independent audit SHA `623a0dc30fd9b762524644f90fbc9988ed1d4a59`.
- User's workstation at that audit revision: **10 targeted tests passed**; **2,156 full tests passed**.
- **16/16** original Vitis HLS cases source-, CSim-, numeric-, resource-qualified under old **fixed-clock, cycles-only** feasibility; zero numerical exceedances; 8 qualified baselines.
- **450.353 seconds** original vendor process time and 2 shared-policy updates.
- Heldout DRL **43 cycles** vs random **43 cycles** on one network: no DRL superiority established.
- The read-only original independent audit launched **zero** vendor programs and modified **zero** original files.
- This does **not** verify a message-passing GNN, new Gymnasium API, clock action, estimated HLS timing or latency-ns reward. No 100-network run under the new contract.

## Next actionable sprint

**Active experiment profile:** [100 training episodes / 30 Vitis HLS attempts each](EXPERIMENT_100_EPISODES.md). Dry-run forecasts only; no wall-clock stop. Total episode/call upper bound: **107 / 3,210**. First finish workstation CPU and a source-pinned native smoke, then run the full explicitly authorized campaign.


**Now:** Run the CPU fixture + full test suite in a clean main checkout; repair regressions; verify original Vitis XML timing fields against installed tool; execute one explicit small source-pinned native smoke and independently replay with `python -m rl_environment.gym_audit --study <path>`. Only after that expand budgets and experiments.

## Stop conditions

Never claim passed new main-branch tests without a workstation run. No native run is warranted merely because prior cycles-only experiments qualified. Do not use Vivado or surrogate latency as a fallback. The old v4–v9 experiments are archived Git history, not future research milestones.

## Branch cleanup completed 31 October 2026

The original cleanup removed 410 paths and retained 46 core test modules. One essential Phi-oracle test was accidentally removed and has been restored from history, giving a net 409 old-path deletions. Including the new Gym and import-integrity tests there are now **49 test modules**. After the assertion fix the workstation passed **15/15 focused and 642/642 full** tests at `f83e5ab`; after adding timing-probe tests, the workstation passed **17/17 focused and 644/644 full** at `a0f5220`. The installed Vitis 2023.2 target/estimate/uncertainty XML was successfully parsed and the raw fields verified on a real case at `01c7f87`, but true HLS scheduling margin is **negative**. Later strict timing corrections and three CPU fixture tests must be rerun before original native HLS. Historical cases remain immutable. The historical 2,156-pass count belongs to a different revision.
