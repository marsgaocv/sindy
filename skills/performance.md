# Skill: performance (v1)
**Inputs:** a profile or benchmark run ID showing the bottleneck.
**Allowed:** implementation-class changes on a branch; formulas and solver settings fixed.
**Checks:** state the hypothesis first (H-NNNN); pin threads; ≥2 warmups + 7 repeats for fast paths; synchronize GPU; alternate method order; report median and IQR; compare at matched dtype and output quality; transfer-inclusive and device-resident times separately.
**Output:** paired `./h compare` against the parent run; accepted only if a declared axis improves beyond frozen noise with no protected-axis regression.
