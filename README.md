# Are fintechs more fraud-resilient than banks? Incident records versus customer complaints

**Design.** Monthly entity panel 2023m1-2024m12 (30 institutions: 5 licensed fintechs [SEDPE] and 25 banks).
Fintech vs bank differences in (i) fraud intensity, (ii) absorption of the January-2024 escalation (difference-in-differences,
event study, PPML), (iii) amplification, persistence and stability, (iv) product composition. Because only five fintechs exist,
all headline inference reports cluster-robust (CR1), wild-cluster-bootstrap and **randomization-inference** p-values.

## Reproduce
```bash
pip install -r requirements.txt
python run_all.py          # ~20 min; writes results/tables/*.tex|csv and results/figures/*.pdf|png
```
Python 3.9+ (tested 3.9). Seeds are fixed in `config.py`.

| Script | Output |
|---|---|
| `src/01_build_panel.py` | processed panel (needs raw workbook; skipped otherwise) |
| `src/02_descriptives.py` | Tables 1-2, Figure 1 |
| `src/03_main_did.py` | Tables 3-5 (gap, DiD, dynamics), Figures 2-3 |
| `src/04_resilience_metrics.py` | Table 6 (amplification, persistence, VR, volatility) |
| `src/05_composition_robustness.py` | Tables 7-8, Figures 4-5 |
| `src/06_frl_outputs.py` | Combined figure, master DiD table, merged descriptives, trimmed robustness table, appendix figure |
| `src/07_measurement_checks.py` | Measurement-choice comparison: product perimeter, estimator weighting, reporting visibility, descriptive facts quoted in the text, Figures 1 and 2 (runtime: over 10 min) |
| `src/08a_build_complaints.py` | Entity-month panel of SFC customer complaints, 2023-2024 (needs raw complaint microdata; skipped otherwise) |
| `src/08b_complaints_benchmark.py` | Records versus complaints: January 2024 steps, difference-in-differences, reporting regimes, pandemic series, Figures 3-4 |
| `src/08c_validity.py` | Placebos, pre-trends, PPML and exclusions for the complaints benchmark |
| `src/08d_step_causes.py` | Tests of alternative explanations for the January 2024 step (simultaneity, non-fraud categories, departments) |
| `src/08e_robustness.py` | Scale dependence of ln(1+x), PPML with exposure offsets, leave-one-fintech-out, differential trends |
| `src/08f_mechanism.py` | Mechanism: licence class versus supervisory tenure versus technology |
| `src/08g_rcr_ppml.py` | Records-to-complaints ratio without the +1 (PPML with complaints as exposure); role of Aval under transaction exposure |
| `src/08h_event_study.py` | Monthly event study for records, complaints and the RCR (Appendix Figure A1) |
| `src/08i_nocontrol_pretrend.py` | Main estimates without the lagged-clients control; relative size of the January 2024 jump versus pre-event changes |

The fraud-record panel is built from internal SFC data provided to the authors and is not distributed; see `data/README.md` for data provenance, cleaning rules and the data dictionary.
