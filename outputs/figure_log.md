# Figure and Table Generation Log

Generated UTC: 2026-04-18T07:36:13.626814+00:00

## Data Sources
- Play-level metrics source: `supervised`
- Play-level metrics file: `C:\Users\Usuario\Documents\bigdatabowl\BigDatabowl\metrics_playlevel_supervised.parquet`
- Supplementary metadata: `C:\Users\Usuario\Documents\bigdatabowl\BigDatabowl\supplementary_data.csv`
- Precomputed 2D UMAP coordinates (reused, no refit): `C:\Users\Usuario\Documents\bigdatabowl\BigDatabowl\paper_outputs\representation_validation\umap_embeddings.csv`

## Generated Figures
- `C:\Users\Usuario\Documents\bigdatabowl\BigDatabowl\outputs\figures\figure_a_dci_dis_quadrant_scatter.png`
- `C:\Users\Usuario\Documents\bigdatabowl\BigDatabowl\outputs\figures\figure_b_epa_distribution_by_dci_quartile.png`
- `C:\Users\Usuario\Documents\bigdatabowl\BigDatabowl\outputs\figures\figure_c_umap_colored_by_dci_dis.png`
- `C:\Users\Usuario\Documents\bigdatabowl\BigDatabowl\outputs\figures\figure_d_team_level_quadrant_profile.png`
- `C:\Users\Usuario\Documents\bigdatabowl\BigDatabowl\outputs\figures\figure_e_dci_dis_marginal_distributions.png`

## Generated Tables
- `C:\Users\Usuario\Documents\bigdatabowl\BigDatabowl\outputs\tables\table_a_archetype_characterization.csv`
- `C:\Users\Usuario\Documents\bigdatabowl\BigDatabowl\outputs\tables\table_a_archetype_characterization.tex`
- `C:\Users\Usuario\Documents\bigdatabowl\BigDatabowl\outputs\tables\table_b_coverage_label_recovery_confusion.csv`
- `C:\Users\Usuario\Documents\bigdatabowl\BigDatabowl\outputs\tables\table_b_coverage_label_recovery_confusion.tex`
- `C:\Users\Usuario\Documents\bigdatabowl\BigDatabowl\outputs\tables\table_b_coverage_label_recovery_metrics.csv`
- `C:\Users\Usuario\Documents\bigdatabowl\BigDatabowl\outputs\tables\table_b_coverage_label_recovery_metrics.tex`
- `C:\Users\Usuario\Documents\bigdatabowl\BigDatabowl\outputs\tables\table_c_metric_correlations_by_outcome_and_result.csv`
- `C:\Users\Usuario\Documents\bigdatabowl\BigDatabowl\outputs\tables\table_c_metric_correlations_by_outcome_and_result.tex`
- `C:\Users\Usuario\Documents\bigdatabowl\BigDatabowl\outputs\tables\table_d_dci_dis_breakdown_by_down.csv`
- `C:\Users\Usuario\Documents\bigdatabowl\BigDatabowl\outputs\tables\table_d_dci_dis_breakdown_by_down.tex`

## Key Parameters and Notes
- Output style: 300 DPI, tight layout, no titles, colorblind-safe palette, axis label font 11pt, tick labels 9pt.
- Metric source selection: `METRICS_SOURCE=auto` resolved to `supervised`.
- Figure A medians: DCI median=0.462206, DIS median=0.187129.
- Global score summary: DCI mean=0.476787, DCI SD=0.072856, DIS mean=0.225552, DIS SD=0.142897.
- Figure A raw Pearson correlation (DCI vs DIS): r=-0.058963.
- Coverage family mapping: `team_coverage_man_zone` values containing `ZONE` -> Zone, containing `MAN` -> Man, else Unknown.
- Team quadrants (Figures A and D) are assigned using play-level median thresholds from Figure A.
- Table A sorted by mean DCI descending as requested.
- Table B confusion matrix is row-normalized by archetype cluster.
- Table B overall cluster purity=0.321305.
- Table B macro-averaged ARI=0.000558, defined as mean one-vs-rest ARI across coverage labels against cluster assignments.
- Table C EPA source: `expected_points_added` from supplementary data.
- Table C air yards proxy: `pass_length` from supplementary data (used as air-yards field).
- Table C completion-indicator correlations in stratified subsets are undefined when the indicator is constant within each subset; these cells are NaN by design.
- Figure E skewness check: DCI skew=1.002147 (skewed), DIS skew=1.345181 (right-skewed).