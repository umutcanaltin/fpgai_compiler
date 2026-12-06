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

**HW-RL-05 source progress, 5 Nov 2026:** Three trainable native-audited
GNN methods + random, multi-network opt-in campaign, original-case
independent replay, matched heldout pair reporting and separate private
Adam/RNG snapshots are implemented on the active feature branch.
All new source remains pending workstation tests. Safe automatic
resume of interrupted original experiments and novelty-aware exact
action admission are still missing; no multi-network native study
has run. Full paper claims require actual multi-seed audited outcomes.

## 5 November 2026 — HW-RL-05 paper environment (new prospective track)

1. Source-only environment/algorithms: typed mixed-operator graph,
   original policy and independent feasibility-first HLS audit
   inherited from HW-RL-01..04. New actor-critic, REINFORCE,
   PPO and random algorithms, source-only schedule/manifest and
   native-call bounded multi-episode campaign are committed;
   **workstation CPU gate still pending**.
2. Native acceptance: targeted + full CPU suites, independent
   pristine source/CSim/E3 replay, fresh 1×2-call smoke for each
   algorithm; preserve old 6.55 ns original timing-failed case.
3. Scientific evaluation: disjoint network families, same per-task
   Vitis-call budget, training/validation/test, matched random/no-GNN
   controls, repeat ≥3 seeds, proper censored feasibility data.
4. Missing technical gates before a full study: tested multi-method
   original native audit, novelty-aware no-op/duplicate action
   handling, crash recovery and optimizer-state resume, automated
   paired paper report, broader classical baselines.
5. Paper: preregistered RQs and explicit novelty versus prior RL/HLS
   and GNN/HLS DSE; experimental effects determine whether novelty
   is supported. Never claim policy superiority prematurely.

See [HW-RL-05 scientific protocol](HARDWARE_RL_PAPER_PROTOCOL.md).

---

**Next gated milestone — Native Gym RL 100×10 learning revision:** Source changes described in [SPRINT_RL_LEARNING_REDESIGN.md](SPRINT_RL_LEARNING_REDESIGN.md) are pending the CPU suite and a an audited fresh smoke-case diagnosis (old native folders deleted to free space); then execute a source-pinned 22-native-call smoke and only after an independent audit consider the 109-episode/1090-maximum-call study. Track full state/action/feasibility/loss curves and matched heldout controls. Do not claim improved learning until verified by comparative evidence.

# Roadmap — canonical Gym-based graph RL research

**31 October 2026; design locked. Workstation verified 24 focused and 651 full tests at `dde0ba6`; actual Vitis 2023.2 XML parsed successfully. Subsequently corrected strict timing feasibility to `EstimatedClockPeriod ≤ TargetClockPeriod − ClockUncertainty` after a real 10/7.664/2.7 ns sample exposed an overly permissive comparison. Strict margin tests passed on workstation; new floating-clock actor tests pending. Original new native Gym qualification remains pending.**
Primary contract: [RESEARCH_QUESTION.md](RESEARCH_QUESTION.md). No external pretrained DRL, no historical experiment tracks as current work.

## Engineering sequence

| Stage | Work | Exit gate |
|---|---|---|
| GYM-00 | Canonicalize specs, clean legacy experiments, preserve source-pinned evidence | Clean main checkout and no conflicting current objectives |
| GYM-01 | Define `Gymnasium.Env` task/reset/step, typed variable graph observations, legal action/observation spaces and reproducible seeds | CPU-only Gymnasium environment checker; no vendor tool on reset |
| GYM-02 | Shared **trainable message-passing GNN**, node/global embeddings, constraints encoder | Same weights process networks with differing depth, width, operator type; backward gradients update GNN |
| GYM-03 | Complete variable-length graph-conditioned architecture decoder with global requested HLS clock period | Default clock-free CLI and learned architecture-conditioned bounded Beta **floating-clock** actor implemented with 0.001 ns action resolution; verify gradients, no fabricated HLS feedback, native receipt and replay. Legal candidate proof, action identity and duplicate rejection, same action space for controls |
| GYM-04 | Original Vitis timing parser, exact source/part/clock binding, HLS timing-closure feasibility, numeric/resource constraints | Fail closed on missing/ambiguous estimated clock OR reported uncertainty and on negative effective scheduling margin; trusted 10/7.664/2.7 ns fixture |
| GYM-05 | **Latency-only reward**: measured HLS whole-top worst cycles × **requested feasible period ns**, no resource penalty | Unit tests include same-cycles/different-clock and different-cycles/different-clock reversals |
| GYM-06 | Separate **from-scratch** online RL trainer: shared GNN+policy, continual across training episodes, checkpoint and optimizer state | **100 training episodes selected**; cap **30 HLS attempts each**, append-only progress and private checkpoints every 10; new source needs CPU verification and first audited native smoke |
| GYM-07 | Minimal real native smoke with independent source/numeric/timing audit on new source-pinned revision | Original Vitis 1-network then multi-network passing evidence; preserve older cases |
| GYM-08 | Frozen unseen-network validation, separate same-checkpoint online-adaptation treatment | Matched original calls, no heldout leakage and documented seed/split integrity |
| GYM-09 | Random/local/evolutionary/Bayesian baselines, GNN/non-GNN ablations | Fair same source-defined floating clock bounds/resolution, constraints, native call budgets; cost measured |
| GYM-10 | Multi-seed study and deeper genuine compiler-supported network families | HLS-estimated ns learning curves, paired confidence intervals, honest negative results |
| GYM-11 | Scientific paper and release gates | Full evidence replay audit, provenance, approved IP/license/history scan before publishing |

## Scientific invariants

One episode = fixed real network, numerical samples, FPGA part and constraints; the environment generates a bounded exploratory clock-action domain internally without user clock inputs. One step = one complete architecture plus policy-selected requested clock and one fresh real Vitis HLS invocation. Only objective is feasible estimated latency in ns. Resources/precision/timing are hard constraints. The same randomly initialized, trainable shared GNN and policy persist across all training episodes. No Vivado, no proxy rewards, no claimed physical Fmax.

## Existing code to reuse

- Real FPGAI Functional/Architectural/Lowered Model IR and HLS emission under `src/fpgai_research/`.
- The previous original Vitis CSim/CSynth source provenance, immutable native result rules and independent HLS auditor.
- Compiler and source-attributed HLS modules plus `tasks.py`/`post_hls_env.py` were extended with legal clock choices and HLS-ns qualification, and passed the reported workstation CPU suite at `01c7f87` (21 focused/648 full); subsequent effective-timing-margin edits still require tests. Legacy `agent.py`/`study.py` remain retired for native research.

## Do not silently substitute

- A handcrafted flat feature MLP for a trainable shared GNN.
- A fixed clock for the globally selectable requested HLS period.
- Requested HLS period for measured physical Fmax.
- HLS cycles alone for qualified estimated ns.
- Saving model weights at checkpoints for external pretrained models.
- Earlier tests/smoke native evidence for a qualified new clock-aware HLS result.

## Engineering verification protocol

1. Source tree stable on `main`, original evidence untouched. New Gym modules passed 15 focused and 642 full CPU tests at `f83e5ab`; later schema-probe code is unverified. Native research remains blocked on installed Vitis report schema and fresh source-pinned audit.
2. Focused unit and negative tests for every new gate.
3. Full active test suite in an isolated clean worktree.
4. Explicit, source-pinned small foreground Vitis smoke; independently replay audit all original cases.
5. Hold out network families and training seeds before large native study.
6. Update [SPRINTS.md](SPRINTS.md), [HANDOFF.md](HANDOFF.md), and [CHANGELOG.md](CHANGELOG.md) after each actual completed stage.

## Open source

The repository is PRIVATE. Do not choose a license or publish without institutional/third-party IP approval, entire reachable Git history security review, original weights/reports confidentiality review and user sign-off.
