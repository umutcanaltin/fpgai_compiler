# Literature-driven experiment design (7 December 2026)

This is a targeted related-work review, not a systematic review or evidence of first-in-field novelty. The primary hypothesis is that a frozen graph-conditioned policy can propose a complete legal architecture for an unseen neural network before its first HLS call, and thereby reduce subsequent synthesis search while preserving qualified whole-top latency. Clock, per-operator parallelism and pipeline decisions are joint variables. A frequency-only objective is a secondary diagnostic. Real native HLS and routed evidence are distinguished; no claim that HLS estimate is measured FPGA execution latency.

| Work | Mechanism | Required comparison/lesson |
|---|---|---|
| AutoDSE, FPGA 2021 / TODAES 2022, https://doi.org/10.1145/3431920.3439464 and https://doi.org/10.1145/3494534 | Bottleneck-guided coordinate optimization | Matched informed-search rule from cold, untrained and learned starts. Internal pressure heuristic is NOT AutoDSE. External reproduction remains separate. |
| ERDSE, 2021, https://doi.org/10.1016/j.gvc.2021.200024 | REINFORCE-derived CNN architecture optimization | RL algorithm alone is not novelty; compare REINFORCE and PPO, report actual original sample costs. |
| Automated Accelerator Optimization Aided by Graph Neural Networks, DAC 2022, https://github.com/UCLA-VAST/GNN-DSE | GNN as HLS QoR surrogate | Distinguish our directly sampled policy from surrogate-guided search. The same-label supervised graph QoR and random-pool controls now test ranking versus direct policy; they are not the original external implementation. |
| Improving GNN-Based Accelerator Design Automation with Meta Learning, DAC 2022, https://dblp.org/rec/conf/dac/BaiSSC22 | Meta-learning for transfer | Distinguish zero-native-feedback frozen initialization from few-shot adaptation. |
| GNN4HLS, TODAES, https://doi.org/10.1145/3570925 | Hybrid control/dataflow graphs, supervised QoR prediction, transfer | Hold out graph structures, not only weights, compare representation ablations. |
| HARP, ICCAD 2023, https://ieeexplore.ieee.org/document/10323853 | Hierarchical graph + pragma representation | Compiler-derived dependency and mapping features need an ablation; not a reproduction of HARP. |
| HLSyn, NeurIPS 2023, https://papers.neurips.cc/paper_files/paper/2023/hash/8dfc3a2720a4112243a285b98e0d4415-Abstract-Datasets_and_Benchmarks.html | 42 programs, over 42,000 labeled designs | Publish reproducible workload manifests and structure disjointness. Kernel benchmark is not an ONNX network benchmark and cannot directly supply our reward. |
| Efficient Task Transfer for HLS DSE, ICCAD 2024, https://arxiv.org/abs/2408.13270 | Active-CEM model-based task transfer across toolchains | Match target evaluation budgets; compare first candidate and final quality; disclose training cost and adaptation scope. |
| Hierarchical Mixture of Experts, AAAI 2025, https://doi.org/10.1609/AAAI.V39I17.34033 | Domain generalization for HLS QoR prediction | Report unseen topologies and family strata rather than aggregate alone. |
| SENNA, 2025, https://doi.org/10.1145/3705731 | Evolutionary joint hardware/software DSE | Evolutionary/elite control in main study, common constraints. |
| FastTuner, 2026, https://doi.org/10.1145/3779423 | GNN/Transformer RL for unseen physical-design configurations | Do not claim first use of GNN+RL on unseen designs. Clarify our semantic network-level compilation and hardware objective. |
| PatternDSE, 2026 preprint, https://arxiv.org/abs/2607.15068 | Pattern-guided FPGA kernel DSE | Compare informed heuristics, not only random. |

## Preregistered analysis

- Primary hybrid comparisons: macro-trained initializer plus coordinate refinement versus cold coordinate; macro-trained initializer plus bottleneck refinement versus cold bottleneck, same first ten native calls. Include untrained initializers, incremental PPO, and PPO-only refinement controls. Do not select the best treatment on test.
- Secondary long-budget comparison: each cold baseline receives thirty calls, learned arms ten. Compare first attainment of 1.00/1.05/1.10 times the longer cold reference's final qualified latency. This is a finite observed reference, not global optimum. Censor failures and retain missing reference targets.
- Report feasible first candidate, best-so-far latency, resource/timing/numerical qualification, paired wins, geometric latency ratios conditional on both feasible, topology/family strata, source proposal counts and recorded vendor seconds. Five independent seed and graph clusters, exploratory intervals not simultaneous.
- Report amortization per trained policy/seed. The training-call break-even is conditional on complete target success and positive mean savings; no claim of guaranteed savings or measured total wall time. Separate development, training, smoke, and evaluation calls.
- Remaining research gaps: original tool-qualified end-to-end run; larger real trained network coverage and held-out families; external AutoDSE/HARP/Active-CEM reproductions beyond the registered internal informed and supervised controls; full setup/hold/pulse-width timing and routed selected hybrid architectures; benchmark release and independently reproducible plots. Do not report literature speedup numbers as FPGAI results.

### Physical validation references
- AutoBridge (2021), https://doi.org/10.1145/3431920.3439289 : HLS pipelining and physical floorplanning interact; no claim that HLS clock is achieved after routing.
- Predicting Post-Route Quality of Results Estimates for HLS Designs using Machine Learning (2022), https://arxiv.org/abs/2205.12397 : separate HLS estimate and post-route outcomes.
- AutoHLS (2024), https://arxiv.org/abs/2403.10686 : learning-based resource-constrained search.
- AMD UG906 and UG835 (2023.2), https://docs.amd.com/r/2023.2-English/ug906-vivado-design-analysis/Check-Timing-Section and https://docs.amd.com/r/2023.2-English/ug835-vivado-tcl-commands/report_timing_summary : require full timing summary and explicit internal clock coverage; OOC is not board signoff.

### Trained application evaluation
- Fast inference of deep neural networks in FPGAs for particle physics (hls4ml, 2018), https://arxiv.org/abs/1804.06913 : evaluate latency/resource/precision tradeoffs on trained networks, not only generated graphs.
- MLPerf Tiny (2021), https://arxiv.org/abs/2106.07597 : separate accuracy, measured latency and energy. FPGAI's optional MNIST workload is not an MLPerf submission; the native sample conformance gate is not classification accuracy or measured energy.

### Representation attribution
GNN4HLS (https://doi.org/10.1145/3570925) explicitly studies graph structure; HARP (https://ieeexplore.ieee.org/document/10323853) separates program graph representation and transformations; Hybrid Graph Representation and Learning Framework for HLS DSE (https://ieeexplore.ieee.org/document/10772109) considers alternative CDFG representations. Our matched terminal-reward policy ablations disable graph message passing and compiler-contract features separately, keeping all other source/action, reward and refinement contracts fixed. Do not infer causation from a comparison with an untrained initializer alone.

### Additional prospective diagnostics (December 2026)
- IronMan, https://arxiv.org/abs/2102.08138 : distinguish native-feedback policy learning and predictive surrogate-assisted DSE; do not claim first GNN/RL hardware exploration.
- Learning to Compare Hardware Designs, https://research.nvidia.com/publication/2024-05_learning-compare-hardware-designs-high-level-synthesis : report frozen QoR ranking concordance alongside predictive error. Only evaluated random and selected pool candidates have native labels; no claim about full-pool ranking.
- CollectiveHLS, https://doi.org/10.1145/3702005 : report training and evaluation calls separately and amortization, not directly comparable speedup.
- Chariot, https://scholars.cityu.edu.hk/en/publications/compiler-aware-heterogeneous-graph-learning-for-hls-qor-predictio/ : compiler-aware heterogeneous graph representations and cross-device generalization motivate feature ablations and target-device tests. Our same-backend transfer is not cross-vendor validation.
- Secondary latency decomposition compares each matched seed/task's best qualified HLS design at first and equal-final budgets. Since latency = cycles × requested period, log ratios separate cycle-count and requested-period changes. Aggregate geometric factors use exactly the same both-qualified pairs; retain missing/unqualified pairs and keep base versus application results separate. Changes in cycles and clock are coupled, not causal contributions, and requested period is not measured routed Fmax. No added native evaluations or changes to primary endpoints. Both warm and fixed/search reports export the original-pair and summary CSVs, automatically included in verified paper collection.
