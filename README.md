# More Participants or More Recordings per Participant? Quantifying the Tradeoff in EEG Machine Learning
 
## Version 1.1.0

[Zenodo archive for this release (DOI 10.5281/zenodo.25553561)](https://doi.org/10.5281/zenodo.25553561)

[Print figures in PDF and PNG](figures/) | [Revised results](reference/revised/) | [Scaling comparisons](reference/foldscale/)

This release includes the reproducibility supplement. For the manuscript use the within-fold task indicator estimates in reference/foldscale (suffix fold), the corrected [recruitment thresholds](reference/revised/25_cost_model/break_even.tsv), [deployment costs](reference/revised/32_deployment_cost/deployment.tsv), [complete-case accuracy](reference/revised/33_complete_case/accuracy.tsv) and [Table S6](reference/revised/supplement_S6.csv). Acquisition times are held at their observed means and intervals use paired participant equivalents. Infinite recruitment thresholds mean no finite cost favors the longer training protocol. The example at 80 EEG minutes is available for [original](reference/revised/25_cost_model/c80_original.tsv) and [corrected](reference/revised/25_cost_model/c80_fold.tsv) scaling.

The files under reference/outputs are historical. [Version 1.0.0](https://doi.org/10.5281/zenodo.25552342) preserves the earlier release.

Analysis scripts for Tatiana Okubo Rocha Pinho and Osmar Pinto Neto. Browse [aggregate results](reference/outputs/) without downloading EEG. Script 31 reports uncertainty, script 32 deployment costs, script 33 complete cases, script 34 training budgets and script 35 training schedules. Script 26 assembles tables and figures. Its historical numbering can differ from the paper.

## Full analysis on Windows

Use a fresh Git clone with Git, AWS CLI, Python 3.14.3 and 3.12.10, a CUDA-capable GPU and several hundred GB of free disk. For an extracted archive, initialize Git and commit the distribution before running. The full run includes repeated neural network training. From PowerShell in the repository root run

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
py -3.12 -m venv .venv-dl
.\.venv-dl\Scripts\python.exe -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r requirements-dl.lock.txt
powershell -ExecutionPolicy Bypass -File scripts/00a_download_hbn_metadata.ps1
powershell -ExecutionPolicy Bypass -File scripts/00c_download_hbn_l100_rest.ps1
powershell -ExecutionPolicy Bypass -File scripts/00d_download_hbn_l100_tasks.ps1
powershell -ExecutionPolicy Bypass -File scripts/00d_download_hbn_l100_tasks.ps1 -Tasks surroundSupp,contrastChangeDetection -Label tier2
powershell -ExecutionPolicy Bypass -File run.ps1
```

The release version of 00a checks out the recorded metadata revisions. Downloads generate local checksums. Keep generated data and outputs private. Compare regenerated TSVs under outputs/ to their namesakes under reference/outputs/. Review record_check.tsv and run_manifest.json for numerical discrepancies and run provenance. Upstream availability and GPU differences may affect replication. The aggregate files are reference values from the study, independent of any subsequent run.

See [release accessions and DOIs](data/README.md).



Shirazi SY, Franco A, Scopel Hoffmann M, Esper NB, Truong D, Delorme A, Milham MP, Makeig S.
HBN-EEG: The FAIR implementation of the Healthy Brain Network (HBN) electroencephalography dataset.
bioRxiv 2024. doi:10.1101/2024.10.03.615261. Individual release DOIs are listed in `data/README.md`.

## License

Code: MIT (`LICENSE`). Text, figures and tables: CC BY 4.0 (`LICENSE-docs.md`). The HBN-EEG
data keep their own license (CC-BY-SA 4.0) and are not redistributed here.
 
## Revision audit

After scripts 01 to 06, run .venv/Scripts/python.exe check_cv.py from the repository root. See D079 in [the decision log](DECISIONS.md). The diagnostic compares 60 original fits with fold specific scaling. The first ten paired draws gave mean MAE differences (five recordings minus one, years) of +0.020, +0.024 and -0.002 with original scaling and -0.058, +0.057 and -0.025 after rescaling at N = 100, 200 and 400. These small subsets do not estimate the full experiment.

The historical table4_model_comparison.tsv corresponds to manuscript Table 5. For the reference model itself read its participant equivalent as N. Independent resampling in script 17 produced artificial intervals for that identity. Local paths and a participant identifier have been redacted from the log.

## Scaling sensitivity (Table S6)

[Paired gains and pointwise intervals](reference/foldscale/contrasts.tsv) | [Participant equivalents](reference/foldscale/people_equivalent.tsv) | [Penalty choices](reference/foldscale/penalties.tsv) | [Minutes to target](reference/foldscale/minutes.tsv) | [Break-even costs](reference/foldscale/cost.tsv)

After the main run, use the same environments from the repository root. Start with an empty sandbox/foldscale directory. Script 36 caches completed fits there for resuming an interrupted run. Use a fresh directory by moving the prior run aside if any inputs, software or options change. The cache and predictions must remain local.

```powershell
.\.venv-dl\Scripts\python.exe scripts\36_fold_scaling.py
$env:OPENBLAS_NUM_THREADS = '1'
.\.venv\Scripts\python.exe scripts\31_uncertainty.py --in-root sandbox/foldscale --out-root sandbox/foldscale
.\.venv\Scripts\python.exe scripts\37_compare_scaling.py
```

Compare sandbox/foldscale/comparison with reference/foldscale. The original and sensitivity estimates use the suffixes orig and fold. The direction columns equal 1 for intervals above zero, -1 for intervals below zero and 0 otherwise. Gains favor the first design when positive. In the equivalent table, interval endpoints are in participants. Divide them by n for per-participant intervals and consult the censor flags before interpretation. Infinite break-even cost means that no finite recruitment cost favored five recordings at that point estimate. See D080 for scope.

## Revised figure assembly

After the main run and the scaling sensitivity commands above, run the following from the repository root in order. Individual data, predictions and intermediate files remain local.

```powershell
.\.venv\Scripts\python.exe scripts\prepare_revision.py
.\.venv\Scripts\python.exe scripts\38_revised_costs.py --fold-root sandbox/foldscale --out-root sandbox/r9
.\.venv\Scripts\python.exe scripts\complete_cases_revision.py
.\.venv\Scripts\python.exe scripts\39_print_figures.py
```

Script 39 uses script 26 with a print layout and writes to sandbox/print/26_manuscript_figures. The diagram in Figure 1 is schematic. The other twelve plots check the coordinates of the lines, points, intervals and bands before and after layout. The print manifest identifies the input hashes. Source tables 2 and 3 correspond to manuscript Tables 3 and 4. Out-of-grid estimates appear as bounds in the manuscript. Figure 6, Figure S1 and the separate resting state learning curves retain their original scaling. ShallowNet scores are unchanged. The table names in the archived original release follow the earlier numbering.
