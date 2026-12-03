# Paper Figure Data

This directory contains a subset of the numerical data used to generate figures in the SAGE paper. It is a partial release of the paper's plotting data.

See the [project overview](../README.md) for paper availability and [reproducibility notes](../docs/reproducibility.md) for the scope of the released artifacts.

## Files

| File | Contents |
|---|---|
| [DMC.json](DMC.json) | Humanoid Run / Walk / Stand and Dog Walk / Stand / Trot; SAGE, TD-MPC2, DreamerV3, and TACO. |
| [Adroit.json](Adroit.json) | Door, Hammer, and Pen; the same four methods. |
| [MetaWorld.json](MetaWorld.json) | Basketball, Disassemble, Hand Insert, and Soccer; the same four methods. |
| [Robustness.json](Robustness.json) | Cheetah Run and Finger Turn Hard; SAGE, TACO, and SimSR, grouped by background-video setting. SAGE includes the 50,000-frame setting; TACO and SimSR include both 1,000 and 50,000. |
| [State-Assisted Methods.json](State-Assisted%20Methods.json) | Dog Stand, Dog Trot, Finger Turn Hard, and Humanoid Stand; SAGE, AAC, RMA, Scaffolder, PIGDreamer, and Policy Distillation. The JSON retains the original `Saffolder` key for Scaffolder. |
| [State-based SAC.json](State-based%20SAC.json) | State-based SAC on Dog Stand / Trot, Finger Turn Hard, and Humanoid Run / Stand. This file contains SAC curves only. |

Each released task–method combination contains four curves; for robustness data this applies separately to each available condition. Ablation results and some other analyses are not included. Task identifiers retain their original compact spelling, such as `humanoidwalk` and `handinsert`.

## JSON Format

Most files use the following structure:

```text
task → method → list of curves
```

`Robustness.json` includes an additional condition level:

```text
task → method → background_video_frames=<value> → list of curves
```

Each curve is a JSON object mapping step keys, stored as strings, to numerical values. Convert the step keys to numbers before sorting or plotting. The files do not encode figure numbers or seed identifiers.

In the three main benchmark files, the horizontal keys represent training frames. DMC values are episodic returns; Adroit and Meta-World values are success rates in `[0, 1]`, displayed as percentages in the figures. Different methods may log at different frame intervals or extend beyond the displayed horizon, so inspect their grids before computing averages or aligning methods. Array positions are not documented seed identities.

The README's [SVG figures](../assets/figures/README.md) are assembled from author-supplied vector PDF panels. These JSON files do not specify smoothing, interpolation, or the full original plotting procedure, so plotting the raw curves is not guaranteed to reproduce those figures exactly. Numerical data are kept separate from display assets. Verify data integrity using [SHA256SUMS](../SHA256SUMS) from the repository root.
