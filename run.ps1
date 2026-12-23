$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
.\.venv\Scripts\python.exe scripts\01_inventory_hbn_metadata.py
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed' }
.\.venv\Scripts\python.exe scripts\02_inventory_hbn_trials.py
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed' }
.\.venv\Scripts\python.exe scripts\03_features_rest_logpsd.py
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed' }
.\.venv\Scripts\python.exe scripts\04_learning_curves_ridge.py
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed' }
.\.venv\Scripts\python.exe scripts\05_features_tasks_logpsd.py
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed' }
.\.venv\Scripts\python.exe scripts\06_task_diversity_ridge.py
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed' }
.\.venv\Scripts\python.exe scripts\07_task_diversity_measurement.py
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed' }
.\.venv\Scripts\python.exe scripts\08_exchange_rate.py
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed' }
.\.venv\Scripts\python.exe scripts\09_age_coverage_ridge.py
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed' }
.\.venv\Scripts\python.exe scripts\10_sex_learning_curves.py
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed' }
.\.venv\Scripts\python.exe scripts\11_sex_task_diversity.py
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed' }
.\.venv\Scripts\python.exe scripts\12_sex_exchange_rate.py
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed' }
.\.venv\Scripts\python.exe scripts\13_prediction_consistency.py
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed' }
.\.venv\Scripts\python.exe scripts\14_per_task_accuracy.py
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed' }
.\.venv\Scripts\python.exe scripts\15_features_rest_cov.py
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed' }
.\.venv\Scripts\python.exe scripts\16_learning_curves_cov.py
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed' }
.\.venv\Scripts\python.exe scripts\17_model_comparison.py
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed' }
.\.venv\Scripts\python.exe scripts\18_windows_rest.py
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed' }
.\.venv-dl\Scripts\python.exe scripts\19_deep_learning_curves.py
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed' }
.\.venv-dl\Scripts\python.exe scripts\19_deep_learning_curves.py --variant shallow_r100
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed' }
.\.venv-dl\Scripts\python.exe scripts\19_deep_learning_curves.py --variant deep4_r10
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed' }
.\.venv-dl\Scripts\python.exe scripts\19_deep_learning_curves.py --variant deep4_tuned
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed' }
.\.venv\Scripts\python.exe scripts\20_learning_curves_spectra19.py
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed' }
.\.venv\Scripts\python.exe scripts\17_model_comparison.py
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed' }
.\.venv\Scripts\python.exe scripts\21_single_study_reliability.py
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed' }
.\.venv\Scripts\python.exe scripts\22_windows_tasks.py
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed' }
.\.venv-dl\Scripts\python.exe scripts\23_deep_task_diversity.py
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed' }
.\.venv\Scripts\python.exe scripts\24_deep_exchange_rate.py
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed' }
.\.venv\Scripts\python.exe scripts\25_cost_model.py
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed' }
.\.venv\Scripts\python.exe scripts\27_features_active_tasks.py
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed' }
.\.venv\Scripts\python.exe scripts\28_task_diversity_tier2.py
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed' }
.\.venv\Scripts\python.exe scripts\29_exchange_rate_tier2.py
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed' }
.\.venv\Scripts\python.exe scripts\30_ridge_predictions.py
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed' }
.\.venv-dl\Scripts\python.exe scripts\23_deep_task_diversity.py --variant with_predictions
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed' }
.\.venv-dl\Scripts\python.exe scripts\23_deep_task_diversity.py --variant steps_matched
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed' }
.\.venv-dl\Scripts\python.exe scripts\23_deep_task_diversity.py --variant windows_matched
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed' }
.\.venv\Scripts\python.exe scripts\31_uncertainty.py
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed' }
.\.venv\Scripts\python.exe scripts\32_deployment_cost.py
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed' }
.\.venv\Scripts\python.exe scripts\33_complete_case.py
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed' }
.\.venv-dl\Scripts\python.exe scripts\23_deep_task_diversity.py --variant rest_long
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed' }
.\.venv\Scripts\python.exe scripts\34_budget_control.py
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed' }
.\.venv-dl\Scripts\python.exe scripts\19_deep_learning_curves.py --variant shallow_e70
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed' }
.\.venv-dl\Scripts\python.exe scripts\19_deep_learning_curves.py --variant shallow_e140
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed' }
.\.venv-dl\Scripts\python.exe scripts\19_deep_learning_curves.py --variant shallow_e280
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed' }
.\.venv\Scripts\python.exe scripts\35_shallownet_schedule.py
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed' }
.\.venv\Scripts\python.exe scripts\17_model_comparison.py
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed' }
.\.venv\Scripts\python.exe scripts\21_single_study_reliability.py
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed' }
.\.venv\Scripts\python.exe scripts\26_manuscript_figures.py
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed' }
