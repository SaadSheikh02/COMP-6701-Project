# Research results package

Start with METHODOLOGY.md, RESULTS.md, DISCUSSION.md and CONTRIBUTION_TASK2_TASK3.md.
progress_report.tex is a self-contained LaTeX report using latex_tables.tex/figures/;
compile from this directory with pdflatex twice (or latexmk -pdf). The compiled PDF
is supplied when local validation succeeds. No fabricated author names or result points.

From parent project/: `.venv-comp6701/bin/python COMP-6701-Project-main/experiments/build_research_report.py`.
This regenerates report content/figures from immutable experiment evidence, not training
or evaluation. It does not update any model/test protocol. Source/experiment/figure
manifests expose hashes, scope and completion status; tables/ includes full numeric CSVs.
Report verification/tests are recorded separately after build.

LOA is Lyrebird, NOT Lion. Legacy search scores are not newly verified results and are
excluded from measured tables. Full curves, controlled scientific ablations, Model D,
remote A100 execution and Grad-CAM/Kepeng spatial findings are not silently supplied.
No dataset/cache/checkpoint files are bundled or deleted by report generation.
