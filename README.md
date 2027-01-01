# climate-velocity-fluctuations

MV2, Munim, Inc. (mv2@munimtech.com). Apache-2.0 (code), CC BY 4.0 (text).

**Question.** Climate isotherms do not move poleward at a steady speed. They jump around from year to year. In a
*moving-habitat model*, can that variability ever help a species keep pace, compared with a habitat that moves
steadily at the same average speed? Prior work reports "variability hurts", but only from simulations and
asymptotics (Bouhours & Lewis 2016; Shen, Shen, Xue & Zhou 2022). Simulations by MacDonald, Lutscher & Bourgault
(2024) show that fluctuations can raise abundance.

**What is here** (`THEORY-FLUCT-2027-01-01.md`, hand proofs, not yet checked by a human expert):
* Theorem A: diffusing species. Fluctuations never raise the long-run growth rate above the mean-speed rate, for any
  habitat and any speed path (energy estimate).
* Theorem B and C: yearly dispersal models. The same holds for Gaussian dispersal on any habitat, and for any
  log-concave dispersal kernel on any log-concave habitat (Prékopa's theorem).
* Theorem D: the log-concave condition is sharp. For every non-log-concave kernel (fat-tailed, bimodal) there are
  habitats and speed alternations where fluctuations turn extinction into persistence. With the Laplace kernel this
  also happens on a two-patch habitat.
* Theorem E: exact closed-form penalty of velocity noise for Gaussian habitats. Redder noise hurts more.

**Checks.** `PLAN-FLUCTCHECK-2027-01-01.md` pre-registers a machine check (`fluct/`, job `fluctcheck-v1`). No
result is claimed from it until it is graded.

The work was done by AI agents working in MV2's name.
