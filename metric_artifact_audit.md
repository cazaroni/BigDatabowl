# Metric Artifact Audit

Summary CSV: `c:\Users\Usuario\Documents\bigdatabowl\BigDatabowl\outputs\tables\metric_artifact_audit_summary.csv`
Quartile CSV: `c:\Users\Usuario\Documents\bigdatabowl\BigDatabowl\outputs\tables\metric_artifact_audit_quartiles.csv`

This audit compares baseline/supervised/optimized artifacts on the same play keys and EPA source.

## Quick Summary
- baseline: N=14108, dci_mean=0.345918, dci_sd=0.125921, dis_mean=0.387336, dis_sd=0.169470, corr=0.928834
- supervised: N=14108, dci_mean=0.476787, dci_sd=0.072856, dis_mean=0.225552, dis_sd=0.142897, corr=-0.058963
- optimized: N=14108, dci_mean=0.003820, dci_sd=0.018953, dis_mean=0.436563, dis_sd=0.229400, corr=0.348185

## Quartile EPA (Q1->Q4)
- baseline: Q1: meanEPA=0.252579, explosive=0.132974; Q2: meanEPA=0.166091, explosive=0.109725; Q3: meanEPA=0.233380, explosive=0.118514; Q4: meanEPA=0.207139, explosive=0.113978
- supervised: Q1: meanEPA=0.283518, explosive=0.110576; Q2: meanEPA=0.268096, explosive=0.093280; Q3: meanEPA=0.206793, explosive=0.110859; Q4: meanEPA=0.100780, explosive=0.160476
- optimized: Q1: meanEPA=0.252579, explosive=0.132974; Q2: meanEPA=0.166091, explosive=0.109725; Q3: meanEPA=0.233380, explosive=0.118514; Q4: meanEPA=0.207139, explosive=0.113978