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

> **HW-RL-09 preregistered reward/split ablation:** The default \`best_improvement\` reward is unchanged. New opt-in \`dense_latency\` returns \`R/(R + L_HLS) − 0.005\` for every independently qualified original Vitis HLS case, including the first; \`R\` is a fixed declared normalization reference (default 10,000 ns), \`L_HLS\` is the *actual* audited whole-network HLS-estimated latency in ns, not a surrogate. Both profiles return −0.05 for genuinely audited infeasible cases; incomplete/contradictory vendor evidence still cannot earn a reward. The independent auditor recomputes the chosen reward from original cases. Validation/test campaigns are now frozen-evaluation-only for trainable methods and require a pinned checkpoint. For broader reproducibility, see the create-only task [suite builder](docs/HARDWARE_REGIMES.md).

> **HW-RL-08 research question clarification:** Infeasibility is a *training signal*, not evidence of a broken RL environment. A source-valid design that exceeds DSP/LUT/BRAM caps or violates independently reported Vitis timing must contribute an audited negative experience. The original reward remains `-0.05` for all HLS-unqualified cases; its size and possible graded alternatives must be treated as preregistered ablations, not silently tuned to obtain qualified examples. Family and cross-family network regimes are now selectable alongside same/general. The scientific contribution requires heldout policy transfer experiments, not only native HLS smoke acceptance.

> **HW-RL-06 prospective factorized environments:** See [source-only environment regime matrix](docs/HARDWARE_REGIMES.md) for `--network-regime same|general` × `--clock-regime fixed|task_fixed|search`. The `general` regime now requires distinct operator/shape ONNX fingerprints, not weight differences. Fixed modes enforce clock constraints before native execution and drop the Beta clock gradient term. This design is still **unverified on native HLS** for the new source commit and is not a learning result.

> **HW-RL-05H protocol amendment (5 November 2026; source-only, unverified):**
> Every native candidate now passes a no-case/no-vendor source-only novelty
> check. The runner binds original journal action identity before `step()`
> re-enumerates the menu. Training/random methods retry no-op/visited
> complete states up to 64 times; these rejected *source* proposals cost
> zero original Vitis calls and are recorded per accepted native trial.
> Frozen deterministic evaluation uses the same GNN's descending actor
> scores and candidate-conditional Beta mean clocks, choosing the first
> source-novel proposal. This is **greedy valid-candidate selection**, not
> the original unconstrained argmax once a duplicate is encountered.
> In the current patch, the likelihood of each accepted native step
> includes the log probabilities of **all preceding rejected source-only
> policy draws**, followed by the accepted draw. REINFORCE and actor-critic
> use that full score-function trajectory; PPO recomputes the likelihood
> of the same full trace on every clipped optimizer epoch. This avoids
> treating rejection sampling as if the accepted draw were unconditioned.
> No extra Vitis reward or feasibility label is assigned to a rejected
> proposal. Publish the rejection frequencies and test the exact
> sampling-likelihood regression before attributing effects. All new
> CPU/native experiments and method comparisons remain pending.
> Automatic continuation of interrupted original case campaigns is
> still not implemented.
>
# FPGAI HW-RL-05 — auditable online learning across neural networks

**Prospective scientific protocol, version 0.1 (5 November 2026).**
Implementation branch: `feature/rl-hardware-knobs-environment-20261104`.
No completed HW-RL-05 multi-network real-Vitis experiment has yet been
run. This specification does not confer publication readiness or prove
algorithm superiority. Keep compiler-paper novelty and research claims
separate from this distinct RL manuscript.

## Research scope and positioning

**Proposed paper direction:** *Auditable Graph-Conditioned Reinforcement
Learning for Compiler-Grounded FPGA Neural-Network Design-Space
Exploration*. A shared GNN acts on the exact typed Functional Model IR
(tensor/operator nodes and directed dependencies) and actual existing
compiler architecture knobs. A joint masked categorical choice and
architecture-conditioned Beta clock actor proposes an entire hardware
state. Every accepted action is synthesized by original Vitis HLS 2023.2
and independently re-audited before learning. We test generalization
to *different network graphs*, not optimization of a memorized model.

**Do not claim first use of RL in HLS DSE:** prior work includes
IronMan-Pro (IEEE TCAD 2022/2023, DOI 10.1109/TCAD.2022.3185540),
gnn4hls (ACM TODAES, DOI 10.1145/3570925),
SENNA (ACM TECS 2025, DOI 10.1145/3705731),
a Q-learning/evolutionary HLS search (ISCAS 2025,
DOI 10.1109/ISCAS56072.2025.11043387), and Chariot
(IEEE TCAD 2026, DOI 10.1109/TCAD.2026.3732102).
The substantive differentiation must be measured: one *source-linked*,
*multi-operator*, *clock-aware*, shared on-policy optimizer with hard
source/CSim/area/timing receipts and cross-network transfer.
Graph-policy methods already exist, so representation alone is not
proof of novelty.

## Falsifiable questions

- **RQ1: Transfer.** With disjoint train/validation/test network
  graphs, does a shared trained policy exceed the matched random
  baseline's *HLS-qualified discovery rate* at a fixed Vitis budget?
- **RQ2: Algorithm choice.** Do the same GNN encoder and action
  distribution yield different real-native learning curves under
  one-step actor-critic, episodic REINFORCE-with-value-baseline,
  and clipped PPO? Is any difference reproducible over seeds?
- **RQ3: Representation.** Is message passing or observed-audit
  trial-history attention beneficial versus exactly matched
  `--no-message-passing` / `--no-trial-history` ablations?
- **RQ4: Clock co-design (future).** Does jointly selected requested
  clock offer a benefit versus a preregistered clock-only/fixed-clock
  baseline? **Not implemented as a comparable HW-RL-05 treatment yet.**

Negative or null outcomes must be reported; policy-gradient execution
or lower training loss does not establish optimization improvement.

## Exact environment and reward contract

One Gym episode has one frozen real Functional Model IR, immutable
weights and CSim samples, a fixed device part, exact five usable resource
caps and numerical error threshold. Observations contain the typed graph,
per-operator source-legal hardware action targets, constraints,
missing-quantity masks and only *previous independently audited* native
feedback. No model weights are exposed as policy features.
Architecture actions are compiler-resolved; unsupported banking, DMA,
clock domains, physical routing and board changes are not in the menu.

The architecture-conditioned clock actor samples a real Beta latent
`u in (0,1)`, maps it to the bounded `[2,32] ns` interval and
canonicalizes to **0.01 ns** for native Vitis 2023.2 XML attribution.
This is not a fixed clock list. The latent probability is used in
policy gradients; the recorded clock is the actual canonical Vitis
requested target. The discrete action is masked by real source
compilability, not guessed HLS feasibility. The current action changes
one source-backed architecture request (or clock only), retaining the
complete previous configuration for all other operators.

Original E3 qualification requires:

```text
CSim passes && max_absolute_error <= epsilon
&& (LUT, FF, DSP, BRAM18K, URAM) <= exact user budgets
&& original HLS estimated clock <=
   original requested clock - original explicit clock uncertainty
&& actual original source/part/numeric/report hashes agree
```

For qualified cases, estimated whole-network latency is
`L(ns) = HLS_whole_top_worst_cycles * requested_clock_ns`.
For rejected cases it is **null**, never a numeric estimate counted
as a qualified performance point. The unchanged reward is
`-0.05` for an independently audited infeasible case, `-0.005`
for the first qualified case, `-0.005` without improvement and
`ln(previous_best_ns/new_best_ns) - 0.005` on improvement.
There is no area/energy reward; all available resources are usable.
No routed FPGA timing, physical Fmax, power or board latency claim.

**Observed HW-RL-04 negative case, not a learning curve:** sampled
operator-5 tile `[1,4,27]` at 6.55 ns; estimated HLS clock
5.935 ns and uncertainty 1.77 ns; effective budget 4.78 ns,
margin **−1.155 ns**. CSim error 0.0003907345, all resources pass,
raw 780 cycles, `qualified=false`, latency null and reward −0.05.
There was one genuine gradient update, but no saved checkpoint.

## Implemented comparisons and algorithmic specifics

| Method | Gradient update | Policy | Evidence |
|---|---|---|---|
| `actor_critic` | one-step TD actor, critic and original-HLS feasibility auxiliary after each audited step | shared GNN + masked categorical/Beta | original independent replay before optimizer |
| `reinforce` | one episode of discounted reward-to-go with a learned value baseline; single optimizer step after full episode | same GNN/actions | independently re-audit each original native step before buffering |
| `ppo` | finite-episode discounted returns; real clipped importance ratios recomputed from stored original action/latent after each PPO epoch; value, entropy and feasibility auxiliary | same GNN/actions | exact original Vitis audit before storing, no vendor calls during optimizer epochs |
| `random` | none | uniform legal discrete action + continuous uniform clock, independent RNG | same original Gym native/CSim/timing gates |

Implemented no-GNN and no-history *ablation flags* disable those
components without changing Gym dynamics. The PPO implementation uses
full-episode on-policy batches (not minibatches), finite returns rather
than GAE, and a learned critic; describe those implementation choices
precisely. Both REINFORCE and PPO update only at episode boundaries;
actor-critic updates after each audited step.

Private evaluation-only `shared_hardware_gnn.npz` checkpoints
remain restore-only and contain **no optimizer state**. Separately,
HW-RL-05 now writes `training_state/episode_*/training_tensors.npz`,
containing the shared GNN, the exact Adam moment tensors, torch CPU
sampling RNG, source SHA and episode/task metadata. This separate
snapshot is validated with `allow_pickle=False` and SHA checks.
It is **not an automatically resumable original-Vitis campaign**:
the remaining original call budget, previous immutable case journal
and source identity must all be reconciled before continuation.
Interrupted native campaigns remain provisional; never relaunch
into an existing case folder.

## Experimental design (preregister before big native runs)

1. Fix FPGA part, compiler/Vitis version, timing uncertainty policy,
   hardware caps, numerical cohort and per-network original HLS call
   budget before testing. Preflight sources first. Use isolated
   create-only output roots for each method, seed and split.
2. Define multiple true network graph families supported by the
   compiler: small MatMul/Gemm and mixed Conv→activation/pool→dense,
   including distinct widths, channels and operator counts.
   Freeze disjoint ONNX fingerprints for train/validation/test;
   separately document graph/size distribution and any overlap in
   architecture families. The manifest refuses exact ONNX-byte reuse
   across splits. Declare sample generation seeds.
3. Start with **one** prospective 1-network×2-call native smoke per
   method, then independent replay. Only after all methods pass
   CPU and native audit gates, register a larger schedule such as
   100 training network episodes × 10 original Vitis steps, with
   explicit authorization for each method/seed. Do not start the
   full study on source modifications alone.
4. Use at least 3 independently initialized seeds (for example
   111, 222, 333) and **identical task schedules and native budgets**
   across methods, with separate independent random streams.
   Repeated networks are counted and identified (they are **not**
   independent distinct-network generalization).
5. Evaluate frozen private in-project checkpoints with no parameter
   update on untouched validation/test networks, matched against
   `random` and no-message-passing controls, and report stochastic
   or deterministic evaluation selection explicitly. No hidden
   architecture search or target-clock grid.
6. Additional evolution/TPE, fixed-clock, no-feasibility-head,
   normalization and cross-device ablations are **planned**, not
   implemented or validated in HW-RL-05. Do not claim comparisons
   against methods that were not run.

## Primary scientific measurements and safeguards

Report **feasible discovery rate at the fixed budget** (denominator
all preregistered tasks), first feasible call index, full original
resource/numeric/timing rejection funnel, tool calls, original Vitis
wall-time, and best qualified HLS-estimated ns per network. When
either method has no feasible result, mark that pair **censored**;
never silently discard it or assign infinite/zero fabricated latency.
Only compare conditional latency ratios for *both-feasible* matched
tasks, accompanied by discovery rates and all censoring categories.
Use paired per-task comparisons, seed-level scatter and bootstrap
confidence intervals where sample sizes support them; report raw
data without artificial monotonic smoothing. The observed incumbent
minimum curve may be monotone by definition but raw reward need not be.

No scientific claim without complete source-pinned independent campaign
replay (`--audit` returns `AUDITED_COMPLETE`), fixed budgets and
frozen heldout results. A complete campaign log before independent
replay has status `COMPLETE_PENDING_INDEPENDENT_CAMPAIGN_AUDIT`.
The source-only `--plan`, CPU fixtures and policy loss are **not**
hardware benchmark results. The repository's current replay checks
original sources, native reports, rewards, task identities and the
journal but does not reconstruct PyTorch optimizer updates.
Treat training proof and native case proof separately.

## Task manifest and commands

The new CLI accepts a source-controlled JSON manifest. Paths are
relative to the *manifest's directory*; each task has
`id`, `split`, `onnx`, `samples`, `part`,
`resource_caps=[LUT,FF,DSP,BRAM18K,URAM]`, and
`max_absolute_error`; `initial_clock_ns` and
`max_parallel_units` are optional (14.00 and 8 defaults).
Example of a **local single-train-network smoke**, not a valid
cross-network scientific study:

```bash
cd ~/Desktop/github_projects/fpgai_compiler
mkdir -p build
python - <<'PY'
import json
from pathlib import Path
doc = {"schema":"fpgai-research/hardware-rl-tasks/v1", "tasks":[{
    "id":"cnn_train_smoke_001", "split":"train",
    "onnx":"demo/cnn_pool_dense.onnx",
    "samples":"rl_hw02_cnn_samples_seed123.npy",
    "part":"xc7z020clg400-1",
    "resource_caps":[53200,106400,220,280,0],
    "max_absolute_error":0.1,
    "initial_clock_ns":14.0
}]}
Path("build/rl_hw05_tasks_smoke.json").write_text(json.dumps(doc,indent=2))
PY

# Safe dry-run; zero vendor calls and no case directory
fpgai-rl-hardware-campaign \
  --tasks build/rl_hw05_tasks_smoke.json \
  --method ppo --episodes 1 --calls-per-episode 2

# Separately, only after all CPU tests pass and native opt-in approved:
fpgai-rl-hardware-campaign \
  --tasks build/rl_hw05_tasks_smoke.json \
  --method ppo --episodes 1 --calls-per-episode 2 \
  --max-total-vitis-calls 2 \
  --vitis /tools/Xilinx/Vitis_HLS/2023.2/bin/vitis_hls \
  --output-root build/rl_hw05_ppo_smoke_seed101_01 \
  --execute-native

# Independent read-only exact-source replay (never reruns Vitis)
fpgai-rl-hardware-campaign \
  --tasks build/rl_hw05_tasks_smoke.json \
  --output-root build/rl_hw05_ppo_smoke_seed101_01 \
  --audit
```

Checkpoints live under `<campaign>/checkpoints/episode_000000/`.
For frozen evaluation, use the same method and network dimensions with
`--evaluation --checkpoint PATH --split test`, requiring a manifest
with genuinely disjoint test models. Full training resume is not
implemented; using an evaluation checkpoint as an optimizer continuation
is prohibited.

## Next acceptance gates

- Workstation PyTorch/Gymnasium/ONNX import and all focused/full CPU
  suites must pass, including `tests/test_rl_hardware_campaign.py`.
- Validate source-only `--plan`, installed CLI from outside checkout,
  missing/duplicate source and invalid budget tests.
- One 2-call fresh original Vitis native smoke *per algorithm*, including
  original replay, completed episode journal and source-pinned case identity.
- If all pass, implement read-only pairwise multi-method comparison,
  exact safe optimizer/RNG checkpoint resume, novelty-aware action masking,
  bounded crash recovery, and additional baselines before the main study.
- Only then schedule the large original Vitis campaigns and draft a
  manuscript around independently measured outcomes.

## Audited matched heldout comparison (HW-RL-05D source-added)

A second installed command `fpgai-rl-hardware-compare` takes two
**completed frozen validation/test** campaign roots from the same
source SHA, seed, original network schedule, source hashes and per-task
original Vitis budget. It independently replays every original native
case in each campaign; then it writes a new create-only pairwise
`comparison.json` and `paired_native_hls.csv`. No new Vitis calls or
optimizer steps are performed.

```bash
fpgai-rl-hardware-compare \
  --tasks build/rl_hw05_tasks_heldout.json \
  --baseline build/rl_hw05_random_test_seed111_01 \
  --candidate build/rl_hw05_ppo_test_seed111_01 \
  --output build/rl_hw05_paper_pairs_ppo_vs_random_seed111_01
```

These paths are illustrative future experiments, **not existing
measured cases**. The comparator refuses train-vs-test leakage,
unequal schedules/budgets and incomplete native runs. It reports
qualified discovery rates and all four censoring categories, first
feasible call and conditional HLS latency ratios. It does not infer
statistical significance from a tiny smoke or fake training data.
The implementation/tests still require workstation verification.


### Source-level reproducibility gates added 5 November

The standalone `hardware_campaign --audit` now reconstructs not
only the emitted source states and original numerical/HLS receipts,
but also the *exact compiler action catalog index* recorded for each
trial. The original case path, source SHA, requested clock, reward,
qualified latency/null censoring and per-episode summaries are
checked without any vendor tool call.

The paper comparator only grants an `INDEPENDENT_NATIVE_CASES_AUDITED`
result after two full successful original-native replays. A direct
unit-test summary over synthetic dictionaries is **unverified** and
is rejected by the paper export gate. No source-level audit
automatically proves that a PyTorch optimizer produced superior
heldout hardware performance; effect sizes must be measured from
frozen, source-matched original Vitis runs.

### Methods and losses

Let `a_t` be the compiler-legal masked discrete action and
`u_t` the original policy-sampled Beta clock latent. Its canonical
Vitis clock `c_t` is recorded exactly; the policy-gradient log
probability is `log pi_theta(a_t|s_t) + log Beta_theta(u_t|a_t,s_t)`.
The three policy objectives differ only in how they use independently
observed reward data:

- One-step actor-critic: TD target `r_t + gamma*V(s_(t+1))` for
  nonterminal steps, plus value loss and the shared observed
  feasibility auxiliary.
- REINFORCE with learned baseline: complete episode discounted
  `G_t = sum_(k>=t) gamma^(k-t)*r_k`; actor loss
  `-mean[log pi_t * (G_t - V(s_t).detach())]`, with critic
  squared error and feasibility auxiliary, once per full episode.
- PPO-Clip: old rollout log probabilities are frozen; each optimizer
  epoch re-evaluates the original observation/action/latent under the
  current GNN, applies the standard
  `min(rho_t*A_t, clip(rho_t,1-eps,1+eps)*A_t)` objective,
  plus critic, entropy and the same feasibility auxiliary.
  Current PPO is full-episode, not minibatch/GAE PPO.

No algorithm uses a learned QoR surrogate as its reward. The
`torch` RNG is private to the active shared-actor run and the
random search baseline uses its own independent NumPy generator.
None of these mathematical definitions claim an empirical advantage
before actual frozen heldout benchmark results.

