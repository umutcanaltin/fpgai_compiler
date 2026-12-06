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

> **HW-RL-09 source addition (requires workstation regression):** A selectable \`best_improvement|dense_latency\` reward profile is bound to original-HLS campaign metadata, native Gym receipts, optimizer provenance and read-only reward replay. Unqualified Vitis designs still receive the **same −0.05** reward; source-illegal edits still cannot receive synthetic negative HLS rewards. A source-only \`fpgai-rl-hardware-suite\` builds explicit train/validation/test scenario plans from existing ONNX manifests, with an optional deterministic six-model CNN/MatMul example generator. No vendor/superiority claims yet for this source revision. See [scenario, split and reward protocol](docs/HARDWARE_REGIMES.md).

> **HW-RL-08 source addition — RL scenarios are learning tasks, not feasibility-chasing exercises (unverified on workstation):** The same native Gym and original `-0.05` penalty for genuinely audited resource/timing/accuracy failures remain intact. Experiment questions now include `same` (one exact model), `family` (different graphs with one source-derived operator family), `general` (different graph structures) and `cross_family` (different operator families), crossed with fixed/task-fixed/search clocks. The source-only manifest validates networks, timing, FPGA caps and audit provenance. No new hardware results claimed for this revision. See [scenario and reward contract](docs/HARDWARE_REGIMES.md).

> **HW-RL-06 source addition (not yet workstation-tested):** Explicit [six network/clock environment regimes](docs/HARDWARE_REGIMES.md) now distinguish one model vs distinct ONNX structures and global fixed clock vs task-conditioned fixed clocks vs source-audited continuous clock search. Fixed modes remove Beta clock exploration and mask clock-only actions before Vitis; PPO likelihood is discrete-only in these modes. The prior 2,097-pass CPU and 2-call refactor HLS receipts were on `2f6caef`, **not** the new regime source. Validate before publishing evidence.

> **5 November 2026 — responsibility-based hardware-RL package layout (re-test required):** Eight original `hardware_*.py` implementations have been relocated into the existing `agents/`, `environments/`, `infrastructure/`, `experiments/`, and `evaluation/` packages; root modules are true module aliases for backward-compatible imports, CLI and monkeypatching. See [package layout](docs/HARDWARE_PACKAGE_LAYOUT.md). The 2,086-pass/3-skip CPU result and four independently audited two-call native smoke runs were validated on `f8ffe2d` **before the refactor**; the new revision requires fresh tests and must not inherit those source-specific receipts.

> **HW-RL-05H source admission/provenance patch (5 November 2026, unverified):** Native campaign records now bind the real *pre-step* source edit, fixing an original-action replay error. A shared pure Gym preflight refuses repeated/no-op complete hardware states before Vitis. Stochastic trainers/random controls can retry at most 64 source-only proposals, while frozen deterministic GNN selection ranks alternative legal source actions with architecture-conditioned mean clocks. The accepted-trial JSON records rejected proposal counts, which are **not** hardware calls. For training, rejected attempts remain in the original policy action-probability tape and contribute to the score of the accepted original HLS result; PPO uses the complete trace likelihood. Rejected proposals never get fake Vitis labels. The source and new regression tests need workstation validation. No interrupted campaign resume or multi-network native learning result is claimed. See [SPRINTS.md](SPRINTS.md).

> **HW-RL-05 update:** The new `hardware_compare.py` can independently
> re-audit two matching complete frozen heldout original-HLS campaigns
> before creating censored-aware paired comparison files. The separate
> `hardware_checkpoint.py` adds tensor-only Adam/CPU RNG snapshots
> at completed episode boundaries. It **does not** implement automatic
> native campaign resume. Both modules and their CPU tests have not
> yet been verified on the user's PC.

> **5 November 2026 — HW-RL-05 online algorithms + bounded campaign
> runner source committed (workstation tests pending).** The user's
> HW-RL-04 workstation passed 40 focused tests, then 33 focused tests;
> one original Vitis 6.55 ns mixed-CNN action produced one independently
> audited negative reward (-0.05) and one genuine GNN optimizer update.
> Rejection was **only HLS scheduling**: 5.935 ns estimate versus
> 4.78 ns effective budget (−1.155 ns margin). CPU GNN operation was
> verified, not multi-network learning or physical speedup.
>
> New `hardware_algorithms.py` adds episodic REINFORCE-with-value-baseline,
> clipped PPO and an independent random control alongside the original
> one-step actor-critic. `hardware_campaign.py` introduces explicit
> source-only plans, source-pinned/opt-in multi-network original-Vitis
> episodes, task splits, persistent evaluation-only checkpoints,
> journaled native outcomes and read-only independent replay. **All
> new HW-RL-05 source and tests still require local verification.**
> See [prospective paper protocol](HARDWARE_RL_PAPER_PROTOCOL.md).

> **5 November 2026 — HW-RL-04 GNN hardware action integration added.**
> HW-RL-03 is now truly native validated on the user's PC: 2,032
> tests passed (17 skipped), and a qualified 15 ns single Gym step
> produced 9,690 ns HLS-estimated latency and −0.005 first-qualified
> reward. A new mixed Conv/MatMul/Gemm shared GNN reuses the original
> directed MessagePass, adds per-operator target embeddings and attention
> over up to 30 original audited trials. A new source-only preview CLI
> and explicit one-Vitis/one-gradient path are on the feature branch.
> **This newly added GNN/agent has not been workstation tested,
> trained, or proven to generalize.** Read
> [HW-RL-04 specification](HARDWARE_ACTION_SPACE.md).

> **HW-RL-03 native Gym source added, testing pending (4 November 2026).**
> The user completed a source-attested, independently audited 14 ns
> CNN Vitis HLS case: 646 cycles × 14 ns = 9,044 ns HLS-estimated
> latency, with +0.007 ns estimated scheduling margin. A new separate
> `GymHardwareNativeEnv` exposes typed graph/action masks and
> one fresh original Vitis call per explicitly authorized step,
> with the existing real-latency reward. The source and CPU-only
> tests now need workstation verification; a true Gym-native step
> has not been run yet. No agent learning or physical speedup claimed.
> See [HW-RL-03](HARDWARE_ACTION_SPACE.md).

> **HW-RL-02 now staged on the RL feature branch (2026-11-04).**
> The user confirmed `fpgai-rl-hardware-space` runs from `/tmp` and
> inspects real Conv/MatMul/Gemm source operators. A new optional
> `fpgai-rl-hardware-native` command reuses original Vitis HLS
> synthesis, numerical CSim and source/clock-timing evidence to
> evaluate one immutable hardware action state. Default is read-only;
> native execution is explicit and still **untested on the workstation**.
> No learning, physical Fmax or achieved hardware improvement is claimed.
> See [HW-RL-02 qualification plan](HARDWARE_ACTION_SPACE.md).

> **4 November 2026 CLI install correction.**
> HW-RL-01 passed 30 focused and 1,982 full CPU tests (21 skipped),
> but the installed `fpgai-rl-hardware-space` entrypoint initially
> could not import the top-level `rl_environment` package.
> Package discovery now explicitly includes both the root RL package
> and the `src/` compiler. Install editable again and run
> `tests/test_rl_installed_cli_packaging.py`, including subprocess
> checks outside the repository. This is a packaging change only;
> no native HLS execution or trained reward is claimed.

> **4 November 2026 — Active RL hardware action-space sprint (separate branch).**
> [HW-RL-01](HARDWARE_ACTION_SPACE.md) exposes the current compiler's
> eight real architecture knobs plus continuous requested-clock actions
> for mixed Conv/MatMul/Gemm graphs, with typed immutable states, source
> compilation, finite action masks and graph observations. The original
> Gym/agent/training evidence is unchanged. This new interface is
> **source-only, untested on the workstation and not yet a native
> reward-producing Gym environment.** Native HW-RL-02 integration and
> original HLS testing are separate acceptance gates.

**LATEST structured real-HLS Gym benchmark:** [GYM_CURRICULUM_L0_L6.md](GYM_CURRICULUM_L0_L6.md) defines L0..L6 immutable increasing complexity environments with source-attested native Vitis, four-to-eight architecture knobs, lock/unlock precision and clock, original CSim/HLS qualification, same-from-scratch GNN, per-stage original-reward-compatible method provenance (original non-curriculum reward unchanged), source-measured MAC-normalized dense HLS-ns reward only for stage runs. `gym_curriculum --list-stages`/`--plan-all` are source-only, `--stage L0` opt-in native requires explicit output and budget. `clock_mismatch_probe` shows actual target/requested XML pairs behind the 850 old `different_reported_target` failures. `gym_curriculum_report` independently audits stage results and pairs trained/untrained real qualified HLS latency within the same task. **No new stage CPU/native tests claimed passed**; run full tests and 22-case L0 audit before stage L0 100×10. Preserve old case folders.\n\n**New smallest real-Vitis GNN learning pilot:** [BEGINNER_MATMUL_100X10.md](BEGINNER_MATMUL_100X10.md). The explicit beginner mode uses one 4/8-wide MatMul, heldout small dimensions, fixed 32 ns/16-bit/6 integer bits, 4 architecture knobs, trained from scratch with ≤1000 original HLS training calls. New beginner reward gives each **strictly qualified** real-HLS cycle result a positive monotonic within-task latency learning signal; normal 5-layer compiler and old full-search reward are preserved. HLS 2023.2 Tcl sets exact 8.640ns margin and auditor accepts missing *XML uncertainty* only from source SHA-attested executed Tcl; report source/hashes/target/estimate still required. New native smoke and independent audit not executed on user workstation yet. Do not confuse previously successful Vitis subprocess exit with real qualified case; old 850 failures must be categorized and initial 22-case smoke must have >=14 qualified and no report-invalid cases before full 1090-call test.\n\n**1 Nov 2026: finished training interrupted during validation — DO NOT RESTART 1000 HLS calls.** Actual `gym_100_train_10_hls_seed101_learning_v3` log confirms 1000 training and nine frozen validation original Vitis invocations, then duplicate architecture/clock exception before summary. Preserve its original source-pinned journal/checkpoint unchanged. Read [INTERRUPTED_1000_CALL_RECOVERY.md](INTERRUPTED_1000_CALL_RECOVERY.md) for independent incomplete-campaign `gym_partial_audit`, provisional learning figures, and separate create-only **90-native-call** checkpoint-based validation/test continuation. Recovery evaluation Git SHA differs from training SHA, so do not claim a continuous 1090-case original-source audit.

**New 100×10 Gym RL learning redesign:** [SPRINT_RL_LEARNING_REDESIGN.md](SPRINT_RL_LEARNING_REDESIGN.md). Source-only changes add 30-step original-HLS history observations, compiler-validated global/local offers (no forced first baseline), native-feasibility auxiliary actor signal, explicit source/CSim/worst-case-cycle/resources/timing failure gates, stochastic frozen-policy evaluation and baseline no-incumbent fallback differentiation. Earlier 1,070-case pilot at `eb4a799` remains immutable and demonstrated **no reliable transfer-learning trend**. Use `python -m rl_environment.qualification_funnel --study build/gym_100_train_30_hls_seed101_paper_v2` to diagnose the original 926 missing timing/qualification cases without a Vitis call. The new campaign is **109 episodes including 100 training, at 10 native steps each = 1090 maximum Vitis calls**, pending CPU smoke and original-native audit. Do not infer success before running tests.

## HW-RL-04: install GNN runtime dependencies on the workstation

The installed GNN CLI requires **PyTorch**, **Gymnasium** and the ONNX
frontend. The default editable install with `--no-deps` intentionally
installs none of these optional extras; success of the CPU test suite
does not guarantee GNN readiness, because tests requiring PyTorch may
skip. Install into the **same activated virtualenv**:

```bash
python -m pip install -e '.[rl,onnx]'
python -c "import torch, gymnasium, onnx; print('torch', torch.__version__)"
python -m pytest -q tests/test_rl_hardware_optional_dependencies.py tests/test_rl_hardware_agent.py tests/test_rl_hardware_gym.py
```

CPU-only PyTorch is sufficient for the graph policy on a Linux CPU.
An alternative wheel source is
`python -m pip install torch --index-url https://download.pytorch.org/whl/cpu`
followed by `python -m pip install 'gymnasium>=1.0,<2'` if the
other dependencies are already present. Re-run the existing
`fpgai-rl-hardware-agent` command **without** `--execute-native`
first; this creates no original Vitis cases or gradient updates.
The CLI reports an explicit install instruction before attempting to
load the model when PyTorch cannot be imported. A corrupted PyTorch
installation must be repaired, not bypassed.

# Gym Graph RL — single active neural-network HLS optimization research track

**AUTHORITATIVE:** [RESEARCH_QUESTION.md](RESEARCH_QUESTION.md). The Gym/GNN/clock-aware source passed **31 focused and 658 full tests** on the user's workstation at `0cc2a22`. An actual Vitis HLS 2023.2 CSynth XML was parsed read-only, revealing that the old raw-target comparison was too permissive; the effective clock-margin gate was corrected and subsequently passed CPU tests. Later 100-episode campaign setup (max 30 HLS calls per episode) and checkpoint/audit updates need a fresh CPU retest. **No new source-pinned original Vitis timing qualification has run.**

## Selected experiment configuration

See [EXPERIMENT_100_EPISODES.md](EXPERIMENT_100_EPISODES.md). **100 training episodes**, plus **seven validation/test/control episodes**, max **30 original Vitis HLS attempts per episode** or **3,210 planned maximum total**; no campaign wall-clock stop. Optional average-compile-time forecasts are planning aids only. Private checkpoints every 10 training episodes, and append-only per-step/per-episode journals. CPU gate and small audited native smoke must precede the large explicit native run.

## What we are building

A Gymnasium-compatible environment with one neural network per episode. Every episode supplies a complete typed network graph, usable FPGA LUT/FF/DSP/BRAM/URAM capacities and a numerical error constraint. The environment outputs a graph observation, and a **single trainable GNN and shared DRL policy initialized from scratch** interacts with it, accumulating experience across networks.

The agent chooses a **complete per-layer architecture plus global requested HLS clock** at each step. The requested clock is *not* supplied as task input. The normal Gym study takes **no clock period or clock-list argument**; the shared policy now trains an architecture-conditioned **Beta distribution** to generate floating-point requested periods within an internal **2–32 ns** safety envelope. Values are canonicalized to **0.001 ns** for stable Vitis Tcl/report hashes. This is not a preselected clock grid or a claim of physical Fmax. Only original HLS synthesis qualifies timing feasibility. Original Vitis HLS CSim+CSynth provides fresh source-attested feedback. The only objective is the lowest **HLS-timing-qualified estimated network latency in ns**. The agent may use all usable FPGA resources and any precision that passes numerical correctness. No area/power/energy reward, no Vivado, no physically measured Fmax.

The environment **does not train itself**; a separate online RL trainer calls `step()`, updates GNN/policy weights after verified native feedback, and persists in-project training checkpoints.

## Paper evidence and learning curves

For the **fresh** source-pinned experiment (after stopping the earlier running campaign) the original `native_steps.jsonl` journal captures every completed architecture + floating-clock action, CSim error, original estimated resources, HLS timing and feasibility, the exact reward and cumulative reward, and per-update actor/critic/entropy/value/advantage/gradient diagnostics. Campaign metadata preserves exact source SHA256 hashes and the implemented reward/optimizer formula. `completed_episodes.jsonl` includes frozen test and adaptive arms. `python -m rl_environment.paper_evidence --study <path> --output <new folder>` is **read-only on the source study** and produces trial/reward/policy-update CSVs, optional learning-curve figures, and exact source snapshots after independent audit. For incomplete runs only, use `--allow-incomplete`, labeling results provisional. Refer to [PAPER_EVIDENCE_SPEC.md](PAPER_EVIDENCE_SPEC.md) and [EXPERIMENT_100_EPISODES.md](EXPERIMENT_100_EPISODES.md); never invent missing historical training diagnostics or commit large private native artifacts to Git.

## Current files and truthfulness

| File | Purpose | Status |
|---|---|---|
| `RESEARCH_QUESTION.md` | Canonical hypothesis, graph/clock/accuracy/reward and experiment definitions | Specification locked in conversation |
| `END_PRODUCT.md` | Acceptance criteria | Planned |
| `ROADMAP.md` | Engineering dependencies and milestones | Planned / tracked |
| `SPRINTS.md` | Current code/evidence versus future tasks | Current |
| `HANDOFF.md` | Safe next-chat continuation and branch/source pins | Current |
| `tasks.py`, `cohort.py`, `clock_actions.py` | Frozen model/tasks, strict 1 ps floating-clock actions, cohort | Learned clock with internal 2–32 ns safety bounds; restricted 1–4-layer source |
| `post_hls_env.py`, `audit.py` | Source-attested CSim/HLS step; legacy read-only cycle audit | Backend modified for clock-aware ns; legacy audit applies only to source-pinned archived pilot |
| `agent.py` | Retained legacy actor–critic with handcrafted graph features | Retired for new Gym research |
| `study.py`, `report.py` | Old report driver / dry-run only | Legacy native study disabled |

The original old-version real Vitis smoke passed an independent **16/16-case** source/numeric/resource audit and had a heldout **43-versus-43 HLS-cycle tie**. It is useful engineering evidence only, not evidence for the revised objective.

## Non-native verification

```bash
PYTHONPATH="$PWD/src" python -m pytest -q \
  tests/test_online_post_hls_env.py \
  tests/test_online_post_hls_audit.py \
  tests/test_online_post_hls_report.py
```

No implicit Vitis/Vivado calls. Use an installed research venv, not assumed system Python. **Do not run the old 100-network cycles-only command as the new paper study.**

## New modules and verification gates

`gym_env.py` implements the currently bounded graph Gym interface; `gym_agent.py` implements the shared trainable GNN and online trainer; `timing.py` and `reward.py` implement the ns feasibility target; `gym_study.py` provides the bounded dry-run/native campaign; `gym_audit.py` replays original native cases read-only, and `gym_report.py` produces only independently audited HLS-estimated results. `baselines.py` supplies random, local-greedy, evolutionary and Parzen-reference search heuristics. No real new study has been run.

## Next implementation gates

Focused Gym contract tests passed **31/31**, with **658/658 full tests** at `0cc2a22`. The actual original Vitis 2023.2 report then parsed successfully; recorded target **10 ns**, estimate **7.664 ns** and uncertainty **2.7 ns**. Effective HLS budget is **7.3 ns**; the report **misses by 0.364 ns**, and the corrected timing parser now marks it unqualified; those corrections passed on workstation. Later source changes for the 100-training-episode campaign and 30-call cap still require a fresh workstation test run. Inspect a completed *existing* original Vitis HLS case with the read-only probe below, then run a bounded new native smoke and independently replay every case.

```bash
# Inspection only: no Vitis invocation and no new science qualification
python -m rl_environment.timing --case /absolute/path/to/existing/HLS/case_0000
```

Use a REAL existing case folder containing `manifest.json` and `fpgai_hls_project/solution1/syn/report/fpgai_model_csynth.xml`. The probe checks field compatibility with the installed Vitis report and requested clock in the manifest. **Timing feasibility must additionally satisfy EstimatedClockPeriod ≤ TargetClockPeriod − ClockUncertainty; a missing margin is not assumed zero.** When an older parser rejects actual Vitis 2023.2 field placement, inspect the safe clock-only schema first:

```bash
python -m rl_environment.timing --case /path/to/real/case_0000 --inspect-schema
python -m rl_environment.timing --case /path/to/real/case_0000
```

Expected Vitis layout to check: user clock target under `UserAssignments/TargetClockPeriod`, estimated HLS clock under `PerformanceEstimates/SummaryOfTimingAnalysis/EstimatedClockPeriod`. The new parser refuses ambiguous, duplicated, conflicting and unsupported evidence. The inspector deliberately exposes no arbitrary XML contents or private model data. **It cannot qualify a new Gym run, numerical correctness, source freshness, FPGA resource fit or physical Fmax.** Source ablation flags `--fixed-clock-ablation-ns 10` and `--no-message-passing` are available but unverified. Add a true tuned Bayesian/TPE baseline and complete matched native runs before the full multi-seed paper experiments. Add tests and new small source-pinned native audit before any large multi-network experiments.

Keep source-pinned original HLS receipts private; no public GitHub release until IP/license/history checks.
