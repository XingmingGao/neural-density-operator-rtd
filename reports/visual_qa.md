# Figure visual QA

Date: 2026-07-30

The regenerated PNG companions for Fig. 4--12 were inspected individually.

- Fig. 4--5: horizontal value labels are readable and do not overlap titles.
- Fig. 6: legends, logarithmic axes, and Ef labels are readable.
- Fig. 7: short strategy annotations remain inside the plotting area.
- Fig. 8: the shared six-strategy legend is outside the panels and is not
  cropped. MLP pure is visible as a red dashed line with square markers,
  including its large high-Ef deviation.
- Fig. 9: the MLP pure residual history is visible through all 82 iterations;
  the seven legend entries, including tolerance, do not cover the curves.
- Fig. 10: MLP pure is drawn as a higher-layer red dashed profile, so it remains
  visible even where the six final profiles nearly coincide.
- Fig. 11: panel titles and colorbar are readable; white cells are missing
  reference cases rather than rendering failures.
- Fig. 12: both model series and the logarithmic axes are readable.

Result: **PASS**. No empty plots, text overlap, legend obstruction, or cropped
labels were observed.
