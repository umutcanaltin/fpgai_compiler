# Explicit optional RL transfer target: Kria K26

The base RL paper catalog targets xc7z020clg400-1 (Zynq-7020). This opt-in contract retargets the same frozen policy and evaluation networks to the distinct xck26-sfvc784-2LV-c device, with no change to the eight-unit source search parallelism limit. The limit is a prospective experiment choice, not a physical limit of the K26.

AMD Kria K26 SOM data sheet DS987, rev 1.6, 25 March 2026, PL resources:
https://docs.amd.com/r/en-US/ds987-k26-som/Programmable-Logic

Capacity order is LUT, FF, DSP, BRAM_18K, URAM. 144 36-Kb BRAM blocks = 288 18-Kb equivalents. These are nominal whole-device programmable logic caps for the research HLS comparison, not platform-reserved capacity, routed utilization, power, board timing or deployment proof. The actual original tool and distinct target smoke remain mandatory.

Use explicitly:
`--transfer-target-json examples/hardware_rl_targets/k26.json`

Do not infer capacity from device names, silently change this contract after outcomes, or replace original results. Same-backend device transfer is not cross-vendor transfer.
