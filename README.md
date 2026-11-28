# Equal-carbon temperature sensitivity in soil incubations

This repository contains the analysis code for estimating temperature sensitivity from the time needed to mineralize a fixed fraction of initial soil organic carbon. It includes the event and pair construction, paired interval likelihood, design simulations, artificial truncation, and reanalysis of published stepwise temperature sensitivities.

## Inputs

Download the two original CSVs from [Zhang's incubation dataset, version 11](https://doi.org/10.6084/m9.figshare.25808698.v11). Place data.csv and studies.csv at the repository root. Obtain the individual R data files from [the published trajectory dataset](https://doi.org/10.6084/m9.figshare.22817525) and place them in external/pnas2024_data/. The global rasters are unnecessary. The [source article](https://doi.org/10.1073/pnas.2313842121) and [data descriptor](https://doi.org/10.5194/essd-18-131-2026) document the original studies.

## Reproduce the analyses

Install the Python packages listed in requirements.txt in a clean environment. Run each command from the repository root. Generated tables are written under results/.

```sh
python scripts/01_build_dataset.py
python scripts/02_events.py
python scripts/ice_q10.py
python scripts/12_ice_q10_strata.py
python scripts/18_q10_pooled_robustness.py
python scripts/07c_interval_estimator.py
python scripts/13_design_simulation.py
python scripts/19_simulation_sensitivity.py
python scripts/06_truncation.py
python scripts/16_pnas_reanalysis.py A B C D
python scripts/17_end_rise_origin.py
python scripts/supplement_diagnostics.py
```

The pooled analysis covers adjacent temperature pairs at five cumulative loss thresholds through 2%. Survey durations and first-sampling dates are defined for each pair. A pair reaching a target before both first samples can be complete for interpolation while providing no finite ratio bound. Study-level bootstrap intervals preserve the association among temperatures, thresholds and soils within a source publication.

The separately published trajectory data describe durations of successive 0.2% increments. They support a related analysis with a different outcome from cumulative time to threshold. The truncation benchmark evaluates interpolated crossing times in full held-out records. It does not supply continuously observed crossing times.
