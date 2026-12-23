# Decision log

Statuses: **Accepted** (approved by Osmar), **Proposed** (awaiting Osmar), **Open** (no proposal
yet), **Superseded by D0xx**.
Entries are never deleted or renumbered.

---

## D001 Two distinct papers; Paper 1 first

* Date: 2026-10-03 | Status: Accepted
* Decision: Paper 1 (participant sufficiency) is developed first. Paper 2 (information
  allocation) is limited to a feasibility check of HBN metadata until Paper 1's proof of concept
  is decided. Hierarchical identifiers are preserved in every Paper 1 output so Paper 2 can reuse them.
* Alternatives: one combined paper; Paper 2 first.
* Rationale: Paper 1 is cleaner and quicker to falsify. The papers are merged if their
  contributions turn out not to be separable.
* Evidence: `docs/research_plan_v1.md`.

## D002 Public data only

* Date: 2026-10-03 | Status: Accepted
* Decision: No new human data collection.
* Evidence: `docs/research_plan_v1.md`.

## D003 Real data first, simulation second

* Date: 2026-10-03 | Status: Accepted
* Decision: Establish the phenomenon on real human data. Simulation is added only if it explains
  a mechanism (between and within subject variability, signal to noise ratio, observations per person).
* Evidence: `docs/research_plan_v1.md`.

## D004 No universal N

* Date: 2026-10-03 | Status: Accepted
* Decision: The target contribution is a framework or empirical method for judging when the
  participant sample is sufficient for a given problem, not a single required N.
* Evidence: `docs/research_plan_v1.md`.

## D005 Roles and numbers of record

* Date: 2026-10-03 | Status: Accepted
* Decision: Osmar runs analyses of record in PowerShell. The AI assistant writes and edits code,
  reads results, runs git only on request, and runs code only for smoke tests and verification,
  writing to `sandbox/` only. Sandbox results are never numbers of record.
* Evidence: `CLAUDE.md`.

## D006 Repository structure and provenance

* Date: 2026-10-03 | Status: Accepted
* Decision: Repository organized for direct publication on GitHub: numbered scripts, a single
  config file, a decision log, raw data outside git with committed checksums, and a
  `run_manifest.json` written by every script of record (git commit, uncommitted change flag,
  config hash, input hashes, package versions, timestamp).
* Rationale: Every manuscript number must trace to a specific code version, configuration, and input.
* Evidence: `README.md`, `src/physioml/provenance.py`.

## D007 HBN-EEG as the primary candidate dataset

* Date: 2026-10-03 | Status: Accepted (as candidate; final choice depends on the task, see Paper 1 Step 2)
* Decision: Healthy Brain Network EEG (HBN-EEG, BIDS releases R1 to R11) is the first dataset examined.
* Alternatives: MIMIC-IV-ECG, TUH EEG, Ninapro (kept as later replication or contrast modalities).
* Rationale: Over 3,000 participants, six paradigms, event files, demographics and CBCL derived
  psychopathology factors in `participants.tsv`; potentially serves both papers.
* Evidence: `docs/research_plan_v1.md`; `data/README.md`.

## D008 Metadata before signals

* Date: 2026-10-03 | Status: Accepted (Osmar ran script 00a on 2026-10-03)
* Decision: Acquire HBN-EEG metadata only (`participants.tsv`, `events.tsv`, JSON sidecars) by
  shallow cloning the eleven OpenNeuro GitHub mirrors, and run the inventory (script 01) before
  downloading any EEG signal files.
* Alternatives: download full releases first; query metadata through the `eegdash` package.
* Rationale: About 0.5 GB instead of hundreds of GB. Answers the Paper 2 feasibility questions
  (participants per task, events per participant per task, task overlap) and constrains the Paper 1
  task choice before any heavy download. Plain git keeps the route transparent and dependency free.
* Evidence: Assistant verification in sandbox on 2026-10-03: shallow clones of ds005505 to ds005516
  (excluding ds005513, which is not HBN) contain real `participants.tsv` and `events.tsv` text
  files; EEG signal files are git-annex placeholders only. Not numbers of record.

## D009 Signal version: HBN 100 Hz downsampled release (L100, BDF)

* Date: 2026-10-03 | Status: Accepted (Osmar started the download under D018 on 2026-10-04)
* Decision: For Paper 1, use the 100 Hz downsampled, 0.5 to 50 Hz filtered BDF version prepared
  for the 2025 EEG Foundation Challenge (`R{n}_L100_bdf`), not the original 500 Hz recordings.
* Alternatives: original 500 Hz BIDS releases from OpenNeuro, NEMAR, or `s3://fcp-indi`.
* Rationale: Roughly 260 GB for R1 to R11 instead of more than 1 TB; a fixed, documented, community
  shared preprocessing that other groups can match exactly; adequate for features below 50 Hz.
  Cost: the first preprocessing steps are not under our control and must be described as inherited.
* Evidence: https://eeg2025.github.io/data/ ; https://sccn.ucsd.edu/download/eeg2025/

## D010 License scope: CC-BY-SA releases only

* Date: 2026-10-03 | Status: Accepted (Osmar, 2026-10-09)
* Decision: Use only HBN-EEG releases R1 to R11 (CC-BY-SA 4.0). Exclude the separate
  non commercial release (`cmi_bids_NC`, CC-BY-NC-SA 4.0), which is hosted only on S3.
* Rationale: The R1 to R11 releases are all on OpenNeuro with DOIs, which makes the analysis fully
  reproducible by others and avoids license mixing.
* Evidence: `data/README.md`.

## D011 Repository license

* Date: 2026-10-03 | Status: Accepted (Osmar, 2026-10-09)
* Decision: Code (scripts, `src/`, configuration) under the MIT License (`LICENSE`); text, figures
  and tables (manuscript, documentation, decision log, outputs) under CC-BY 4.0 (`LICENSE-docs.md`).
  The HBN-EEG data keep their own license (CC-BY-SA 4.0, D010) and are not redistributed.
* Alternatives: GPL for code (restricts reuse in other projects); one license for everything.

## D012 Python environment: dedicated venv inside the project

* Date: 2026-10-03 | Status: Accepted (Osmar created the dedicated environment on 2026-10-03)
* Decision: A virtual environment dedicated to this project at `.venv` in the repository root
  (gitignored), built from `requirements.txt`. Exact versions of record are frozen in
  `requirements.lock.txt` (committed, ASCII encoded). Scripts are run with `.\.venv\Scripts\python.exe`
  directly, without activation. Base interpreter: Python 3.14.3.
* Alternatives: conda with `environment.yml` (original proposal under D006); the shared environment
  at `HOME\Projects\.venv` used by other projects.
* Rationale: conda is not installed. A shared environment would put other projects' packages into
  this project's lock file, and an upgrade made for another project could silently change this
  project's results. Direct calls avoid execution policy changes.
* Evidence: PowerShell sessions of 2026-10-03 (`conda` not recognized; shared environment confirmed).

## D013 Data stored outside the repository and outside OneDrive

* Date: 2026-10-03 | Status: Superseded by D014
* Decision: Downloaded data live under the folder named by the user environment variable
  `PHYSIOML_DATA_ROOT` (suggested `C:\physioml_data`). If unset, `data/` in the repository is used.
  Data paths in `config/project.yaml` are relative to this root. Checksums and dataset commits stay
  in the repository (`data/checksums/`) so the exact data version remains documented in git.
* Alternatives: keep data inside the repository folder.
* Rationale: the repository sits in a OneDrive synced folder; about 26,000 metadata files and about
  260 GB of signals must not sync to the cloud. The code stays where the assistant can read it.
* Evidence: repository location `HOME\OneDrive\Documents\Claude\Projects\PAPER_AI_SAMPLESIZE`.

## D014 Project outside OneDrive; data inside the project, excluded from git

* Date: 2026-10-03 | Status: Accepted (Osmar moved the project on 2026-10-03)
* Decision: The repository lives at `HOME\Projects\PAPER_AI_SAMPLESIZE`, outside any
  synced folder. Downloaded data live in `data\raw\` inside the project, which `.gitignore`
  excludes. `PHYSIOML_DATA_ROOT` is not set; it remains available if the data must later move to
  another drive. Zip archives are never committed.
* Alternatives: D013 (repository in OneDrive, data in a separate folder).
* Rationale: Git, a Python environment, and large data gain nothing from cloud sync and risk sync
  conflicts. GitHub is the backup for code and documentation. One folder is simpler to operate.
* Evidence: D013; PowerShell session of 2026-10-03.

## D015 Trial marker definitions for the inventory

* Date: 2026-10-04 | Status: Accepted (Osmar, 2026-10-09)
* Decision: For counting purposes only, one trial marker per task is defined as an event value in
  `events.tsv` (patterns in `config/project.yaml`, section `inventory`):
  contrastChangeDetection `left_target` or `right_target`; surroundSupp `stim_ON`;
  symbolSearch `trialResponse`; seqLearning6target and seqLearning8target `dot_noN_ON`;
  RestingState `instructed_toOpenEyes` or `instructed_toCloseEyes` (blocks, not trials).
  The four movie tasks have no trials. A participant counts toward a task only if every run of
  that task is flagged `available` in `participants.tsv`.
* Alternatives: counting all events; counting button presses or feedback events; including runs
  flagged `caution`.
* Rationale: These events mark one stimulus presentation each and allow the within person
  repetition dimension of Paper 2 to be quantified before any signal download. Validity rules
  (response correctness, artifacts, minimum duration) are separate later decisions.
* Evidence: event structure inspected in sandbox clones (assistant, not of record);
  `scripts/02_inventory_hbn_trials.py`.

## D016 Provenance check ignores the script's own output folder

* Date: 2026-10-04 | Status: Accepted (Osmar, 2026-10-09)
* Decision: `run_manifest.json` reports uncommitted changes only outside the running script's own
  output folder, and lists the offending files (`git_uncommitted_files`).
* Rationale: The first run of script 01 was flagged as having uncommitted changes partly because
  the files it had just written counted as changes. The check must detect uncommitted code, config,
  or documentation, not the run's own results.
* Evidence: `outputs/01_inventory_hbn_metadata/run_manifest.json` of 2026-10-04T06:09:11Z.

## D017 Paper 1 primary analysis: resting state EEG, chronological age

* Date: 2026-10-04 | Status: Accepted (chosen by Osmar on 2026-10-04)
* Decision: The Paper 1 proof of concept uses HBN-EEG resting state recordings to predict
  chronological age (regression). Secondary targets (for example sex, p_factor) as contrasts in
  signal strength remain open and will be decided separately.
* Alternatives: contrast change detection, surround suppression, movie watching; sex or
  psychopathology factors as the primary target.
* Rationale: Resting state has the largest number of participants with available data in the
  inventory (script 01) and the simplest structure. Age has a strong, well documented EEG
  signature in children and adolescents, so a participant level learning curve has room to rise
  and then flatten, which is what the framework needs to demonstrate.
* Evidence: `outputs/01_inventory_hbn_metadata/task_availability.tsv`. Note: the Paper 1 novelty
  search (Step 1) is still to be completed and could change the framing, not the dataset.

## D018 Signal acquisition: resting state files only, 100 Hz BDF, from S3

* Date: 2026-10-04 | Status: Accepted (dry run confirmed `NeurIPS25`; Osmar started the download on 2026-10-04)
* Decision: Download only the resting state recordings and dataset level metadata of releases R1
  to R11 of the 100 Hz BDF version (D009) from the public bucket `s3://nmdatasets` with the AWS CLI
  (`scripts/00c_download_hbn_l100_rest.ps1`), and record a SHA256 checksum per file in
  `data/checksums/hbn_l100_rest_sha256.tsv`. The full release zips (about 260 GB) are not needed
  for Paper 1.
* Alternatives: full 100 Hz zips from the SCCN server (`00b`); original 500 Hz resting state files
  from OpenNeuro (about 300 GB by the annex sizes, preliminary).
* Rationale: About 40 GB (estimate) instead of 260 GB or more; same preprocessing as D009; per file
  checksums give exact traceability. Other tasks can be fetched the same way later for Paper 2.
* Evidence: https://eeg2025.github.io/data/ (S3 access); https://registry.opendata.aws/eegdash/
  (bucket listed as public, no account required).

## D019 Byte identical files across platforms

* Date: 2026-10-04 | Status: Accepted (Osmar, 2026-10-09)
* Decision: Metadata clones are made with `core.autocrlf=false`, so files are byte identical to the
  published datasets. All tables, manifests, and checksum files written by the scripts use LF line
  endings on every platform.
* Rationale: On Windows, git converted line endings in the cloned metadata and pandas wrote CRLF
  tables. Content was the same, but SHA256 checksums of inputs and outputs would differ between
  machines, defeating the purpose of recording them.
* Evidence: git warnings in the PowerShell session of 2026-10-04 (CRLF will be replaced by LF).

## D020 Resting state segments: eyes open and eyes closed

* Date: 2026-10-04 | Status: Accepted (Osmar, 2026-10-04); implementation accepted 2026-10-09 (D026)
* Decision: Both eyes open and eyes closed segments of the resting state recording are used.
  Proposed implementation (Proposed, part of D021): features computed separately per condition and
  concatenated, so the model can use condition specific information such as eyes closed alpha.
* Alternatives: eyes closed only; eyes open only; pooling both conditions into one spectrum.

## D021 Feature set for the baseline model: log spectral power per channel

* Date: 2026-10-04 | Status: Accepted (Osmar, 2026-10-04); implementation details accepted 2026-10-09 (D026)
* Decision: Log power spectral density per channel (Welch), per condition (D020). Frequency range,
  resolution, and channel set to be fixed in script 03 and logged before the run of record.
* Rationale: Standard, interpretable, and defensible baseline for EEG age prediction.

## D022 Fixed held out test set of about 600 participants

* Date: 2026-10-04 | Status: Accepted (Osmar, 2026-10-04); stratification details accepted 2026-10-09 (D025)
* Decision: About 600 of the eligible resting state participants (roughly 20 percent) form a fixed
  test set, drawn once with the project seed, stratified by age bins, sex, and release, and never
  used for training at any N. The remaining participants form the training pool.
* Rationale: A fixed, independent test population makes every point of the learning curve
  comparable; stratification keeps its age distribution representative.

## D023 Resamples per N

* Date: 2026-10-04 | Status: Accepted: at least 30 (Osmar, 2026-10-04); 100 for fast models (Osmar, 2026-10-09)
* Decision: At least 30 independent participant subsets per N. For fast deterministic models,
  100 subsets are proposed: the standard deviation across resamples is then estimated to within
  about 7 percent instead of about 13 percent with 30.
* Caveat to report: when N approaches the size of the training pool, subsets overlap heavily and
  the spread across resamples understates the true sampling variability. Points with N above about
  half the pool will be marked accordingly.

## D024 Models: ridge regression first, deep network second, on identical subsets

* Date: 2026-10-04 | Status: Accepted (Osmar, 2026-10-04)
* Decision: The proof of concept uses ridge regression on log spectral features (script 04). If the
  phenomenon holds, a compact convolutional network on the raw 100 Hz signals (for example the
  ShallowNet or Deep4 architectures in braindecode) is trained on exactly the same participant
  subsets (`subsets.tsv` of script 04) and evaluated on the same fixed test set.
* Alternatives: deep network only; ridge only.
* Rationale: Ridge is deterministic, so its spread across resamples isolates participant sampling
  variability, and it runs in minutes. The deep network then tests whether higher capacity models
  need more participants to reach their plateau, a factor the research plan names explicitly.
  Deep network training adds initialization variance, which its own design must separate.

## D025 Ridge pipeline details

* Date: 2026-10-04 | Status: Accepted (Osmar, 2026-10-09)
* Decision: Standardization fitted on the training subset, then RidgeCV with 41 values of the
  regularization strength from 10^-3 to 10^7, chosen by efficient leave one out on the training
  subset only. 100 resamples per N (D023). Subsets drawn without replacement with a seed derived
  from (project seed, N, resample), so they can be regenerated exactly. Outputs per resample: test
  MAE, R2, Pearson r, chosen strength, a flag when it sits at the grid edge, and the MAE of
  predicting the training subset mean age. Test set stratified by 5 age quantile bins, sex, and
  release; strata with a single member are merged into the next coarser level.
* Evidence: `scripts/04_learning_curves_ridge.py`; sandbox smoke test on synthetic signals
  (pipeline only, not of record).

## D026 Feature extraction details

* Date: 2026-10-04 | Status: Accepted (Osmar, 2026-10-09)
* Decision: Segments start 2 s after each eyes open or eyes closed instruction and end at the
  earliest of the nominal block length (20 s open, 40 s closed), the next event, or the end of the
  recording. Participants need at least 45 s eyes open and 95 s eyes closed. Average reference.
  Welch PSD with 2 s windows (0.5 Hz resolution), 50 percent overlap, median across all windows of
  a condition, 1 to 40 Hz, log10. Features: condition by channel by frequency, concatenated.
  Participants with a channel set different from the first participant are excluded and listed.
* Rationale: The 2 s skip removes the eye movement transition; the median makes the spectrum
  robust to transient artifacts without an artifact rejection step; average reference removes the
  flat Cz reference channel. Some resting state recordings continue into the next task, so
  segments are bounded by the next event.
* Evidence: real event files inspected in sandbox; `scripts/03_features_rest_logpsd.py`.

## D027 Novelty verdict: Papers 1 and 2 are not novel as formulated

* Date: 2026-10-04 | Status: Superseded by D028 (Osmar, 2026-10-09: the verdict stands; D028 is the
  reformulation chosen)
* Decision: Participant level learning curves for EEG and the comparison of more participants
  versus more data per participant are already published (Bomatter and Gouk 2025; Seibel et al.
  2026; de Oliveira et al. 2026). The papers will not proceed as formulated. Candidate
  reformulations A to D are listed in `literature/novelty_assessment.md`; the choice is Osmar's.
* Rationale: Research plan Step 1 requires reformulating or abandoning before substantial
  investment if the question is already answered.
* Evidence: `literature/search_log.md`, `literature/novelty_assessment.md`.

## D028 One merged paper; central question on task diversity

* Date: 2026-10-04 | Status: Accepted (Osmar, 2026-10-04)
* Decision: Papers 1 and 2 are merged into one paper (reformulation D in
  `literature/novelty_assessment.md`). Central novel question: does recording more tasks from the
  same person substitute for recruiting more people? All analyses of record so far (scripts 01 to
  04) are kept; the participant learning curve is reported as an independent confirmation of
  recent EEG scaling work in a different regime (regression target, linear model, pediatric
  sample, single study reliability).
* Rationale: Recording additional tasks from an enrolled participant is cheaper and easier than
  recruiting a new participant; whether it buys equivalent generalization is untested.
* Evidence: searches 13 and 14 in `literature/search_log.md` found no controlled comparison of
  within person task diversity against participant count (provisional; absence of evidence).

## D029 Primary and secondary questions of the merged paper

* Date: 2026-10-04 | Status: Accepted (Osmar, 2026-10-04)
* Decision: Primary question (a), training side: does adding more task recordings from the people
  already in the training set substitute for recruiting more people, when every new test person
  provides a single resting state recording? Secondary question (b), measurement side: does
  recording several tasks from every person, including test persons, improve prediction?
* Generalization target (research plan, principle 8): new people, never seen in training; for (a)
  each test person is represented by resting state only.

## D030 Budget unit and cost model

* Date: 2026-10-04 | Status: Accepted (Osmar, 2026-10-09)
* Decision: Training sets are compared at matched minutes of EEG (primary budget unit). A cost
  model in which each participant carries a fixed recruitment and setup cost plus a per minute
  recording cost is applied as a sensitivity analysis, giving the exchange rate between adding a
  task and adding a person across a range of plausible cost ratios.
* Alternatives: number of recordings (ignores the 2 to 14 minute differences between tasks);
  number of participants only.
* Implementation status (2026-10-09): matched minutes are implemented (scripts 08 and 12, minutes to
  target); the cost model sensitivity analysis is not yet implemented and is kept (Osmar, 2026-10-09).

## D031 Person grouped regularization selection

* Date: 2026-10-04 | Status: Accepted (Osmar, 2026-10-09)
* Decision: Whenever a training person contributes more than one recording, the ridge
  regularization strength is selected by cross validation grouped by person (all recordings of a
  person in the same fold), never by leave one recording out.
* Rationale: Recordings from the same person are not independent; ungrouped selection would leak
  person specific information and favour weak regularization. This is the distinction between unit
  of observation and unit of independence named in the research plan.

## D032 Task pool in two tiers

* Date: 2026-10-04 | Status: Accepted (Osmar, 2026-10-09)
* Decision: Tier 1 uses resting state plus the four movies (DespicableMe, DiaryOfAWimpyKid,
  FunwithFractals, ThePresent): passive, short, and jointly available for about 2,070 participants.
  Tier 2 adds surroundSupp and contrastChangeDetection (about 1,290 participants with all seven).
  Excluded: symbolSearch (joint availability falls to about 860) and the two seqLearning versions
  (mutually exclusive: no participant has both, so they cannot act as one task).
  Run Tier 1 first as the proof of concept; Tier 2 only if Tier 1 is informative.
* Follow up (Osmar, 2026-10-09): Tier 1 was informative, so Tier 2 is run with the ridge models, as
  the strongest test of whether different kinds of task carry different information.
* Evidence: `outputs/02_inventory_hbn_trials/task_coavailability.tsv` (pairwise, of record);
  joint counts for nested task sets computed by the assistant in the sandbox from the same metadata
  (the resting state count, 2,684, matches the record exactly); to be produced of record by the
  next script. Age distribution is unchanged across the nested sets (median about 9.8 years).

## D033 Test set reused for question (a)

* Date: 2026-10-04 | Status: Accepted (Osmar, 2026-10-09)
* Decision: Question (a) evaluates on the same fixed 600 person test set as script 04 (D022), which
  needs resting state only. The training pool is every non test participant with all tasks of the
  tier. Question (b) uses the subset of those 600 who also have all tasks of the tier.
* Rationale: The one task point of the new grid then coincides with the script 04 design, so the
  learning curve and the task experiment share one reference.

## D034 One feature space for all tasks

* Date: 2026-10-04 | Status: Accepted (Osmar, 2026-10-09)
* Decision: For pooling recordings across tasks, every recording (resting state included) is
  summarized the same way: log PSD per channel, median over 2 s Welch windows of the whole task
  period, 1 to 40 Hz, average reference. A task indicator is added as a feature. The resting state
  only baseline is recomputed with these features and reported next to the eyes open and eyes
  closed version of script 03.
* Rationale: Rows from different tasks must share one feature space; the eyes open and eyes closed
  split exists only for resting state.

## D035 Resamples and grid for the task experiment

* Date: 2026-10-04 | Status: Accepted (Osmar, 2026-10-09)
* Decision: 50 resamples per cell (at least 30 per D023), N in 25, 50, 100, 200, 400, 800 (limited
  to the training pool), K in 1, 2, 3, 5 tasks per person with resting state always included. For
  each (N, resample) the same people are used at every K (paired design); the extra tasks are drawn
  at random per (N, resample, K).
* Rationale: Each fit involves up to 4,000 training rows; 50 resamples keep the run to a few hours
  on a laptop while the paired design removes between people variability from K comparisons.

## D036 Two task alignments, run on identical subsets

* Date: 2026-10-04 | Status: Accepted (Osmar, 2026-10-09)
* Decision: Script 06 fits every training set twice: (1) "indicator": one standardization over all
  rows plus a task indicator (D034); (2) "taskwise_z": every feature z scored within each task over
  the training rows, with test resting state rows scaled by the training resting state statistics.
* Rationale: Recordings from different tasks differ systematically in their spectra. Whether extra
  tasks help can depend on how those differences are handled, and a reviewer would ask. In the
  sandbox, synthetic data built with task specific amplitudes gave opposite conclusions under the
  two alignments (pipeline test only, not evidence about real EEG), so both are run and reported.
* Evidence: `scripts/06_task_diversity_ridge.py`; `src/physioml/ridge.py` (kernel ridge verified to
  match scikit-learn ridge to 1e-14 in the sandbox).

## D037 Definition of regularization collapse

* Date: 2026-10-05 | Status: Accepted (Osmar, 2026-10-09)
* Decision: A fit has collapsed when its chosen ridge strength is at or above 10^6 (config
  `collapse_alpha`). Script 07 also records a prediction based check (SD of test predictions below
  10 percent of the SD of test ages) to confirm that the threshold identifies fits that predict
  close to the mean. Collapse rates are reported for scripts 04, 06 and 07 (script 08).
* Alternatives: only the grid edge flag of scripts 04 and 06 (undercounts: in script 06 most
  collapsed fits chose about 1.8 x 10^6 to 5.6 x 10^6, below the grid edge of 10^7).
* Evidence: `outputs/06_task_diversity_ridge/results.tsv` (assistant reading of the outliers at
  N = 200 and 400).

## D038 Exchange rate statistics

* Date: 2026-10-05 | Status: Accepted (Osmar, 2026-10-09)
* Decision: Script 08 summarizes scripts 04, 06 and 07 without new model fitting: people
  equivalents (rest only people giving the same mean MAE, interpolated in log N, with 2,000
  bootstrap replicates over resamples), EEG minutes needed to reach MAE targets of 2.3 to 1.8 years,
  paired differences between K tasks and rest only on identical people, collapse rates (D037), and
  the age distribution of record.

## D039 Question (b) reported as a whole protocol comparison

* Date: 2026-10-05 | Status: Accepted (Osmar, 2026-10-09)
* Decision: The headline statistic for question (b) compares two complete protocols on identical
  training people: training with K tasks and averaging each test person's K predictions, against
  training and testing with resting state only. Script 08 writes it (`protocol_comparison.tsv`).
  The within model gain of script 07 (same model, rest only versus averaged) is kept as a secondary
  decomposition.
* Rationale: A practitioner chooses a protocol, not a model; the comparison must include both the
  training and the measurement side of adding tasks.

## D040 Age coverage and out of range prediction

* Date: 2026-10-05 | Status: Accepted (Osmar, 2026-10-09)
* Decision: Script 09 trains on people from an age window only, 10 to 17 years (suggested by Osmar)
  and 5 to 10 years, and on the full range at the same N (50 to 400, 50 resamples), always testing
  on the full fixed test set of script 04. Reported: overall MAE, MAE inside and outside the window,
  MAE and mean signed error per test age band (5 to 7, 7 to 10, 10 to 13, 13 to 17, 17 to 22).
  Model and features as scripts 03 and 04.
* Rationale: Tests whether recruiting across the target age range matters more than recruiting more
  people in a narrow band, and quantifies extrapolation error. Literature search (2026-10-05) found
  extrapolation failures reported for brain MRI and noted for pediatric EEG, but no systematic test
  on HBN or of its interaction with sample size.

## D041 Fix: uncommitted change check truncated the first path

* Date: 2026-10-05 | Status: Accepted (Osmar, 2026-10-09)
* Decision: `physioml.provenance` now reads `git status --porcelain -z` without stripping the output.
  Before, stripping removed the leading space of the first status line, so its path lost one
  character ("utputs/..."), no longer matched the script's own output folder, and was reported as an
  uncommitted change. Script 08 is rerun so that its outputs of record carry a clean manifest.
* Scope of the bug: it could only add false alarms, never hide a real uncommitted file, so every
  manifest reported clean before this fix remains valid.
* Evidence: `outputs/08_exchange_rate/run_manifest.json` of 2026-10-05T05:24:13Z (the only listed
  file was the script's own `people_equivalent.pdf`); fix tested on a scratch repository in the sandbox.

## D042 Sex as a second target

* Date: 2026-10-05 | Status: Accepted (Osmar, 2026-10-09)
* Decision: Scripts 10 and 11 repeat the learning curve (script 04) and both task diversity
  questions (scripts 06 and 07) with sex as the target, on exactly the same training subsets, test
  sets, features and model family: ridge regression on the label coded 1 for female and 0 for male
  (a least squares linear classifier), with the same regularization selection. Metrics: AUC
  (primary) and balanced accuracy with the threshold at the training prevalence; chance is 0.5.
* Alternatives: logistic regression (a different model family would confound the comparison with
  the age results; it can be added as a sensitivity analysis).
* Rationale: Sex is also a person level label, so the hierarchical argument predicts the same
  answer as for age; a different answer would be informative. The sample is 65 percent male, so
  raw accuracy would be misleading.

## D043 Exchange rate statistics for sex

* Date: 2026-10-05 | Status: Accepted (Osmar, 2026-10-09)
* Decision: Script 12 mirrors script 08 for sex: people equivalents in AUC for question (a) and for
  the averaged protocol of question (b), minutes needed to reach AUC 0.75 to 0.90, and collapse rates
  for scripts 10 and 11 (2,000 bootstrap replicates). Interpolation code moved to `physioml.curves`.

## D044 Mechanism analysis: error decomposition across a person's recordings

* Date: 2026-10-05 | Status: Accepted (Osmar, 2026-10-09)
* Decision: Script 13 refits the five task training sets of script 06 at N = 200 and 800 (20
  resamples each, indicator alignment) for age and sex, keeps every test recording's prediction, and
  splits each test person's prediction error into a person part (mean over the person's recordings,
  not removable by averaging) and a task part (deviations from that mean, removed by averaging).
  Reported: within person share of error variance, ICC of predictions across tasks, and the mean
  squared error with resting state alone versus the average of five recordings.
* Rationale: Explains why averaging recordings helps sex prediction (+0.03 AUC, more than doubling
  training people) but helps age prediction little (scripts 07, 08, 11). The age fits reproduce the
  script 06 and 07 fits exactly (same subsets and selection seeds).

## D045 Per task accuracy follow up of the mechanism analysis

* Date: 2026-10-06 | Status: Accepted (Osmar, 2026-10-09)
* Decision: Script 14 reads the predictions of script 13 and reports each single recording's
  accuracy, the correlation of each recording's error with the resting state error, and resting
  state alone versus the four movies averaged versus all five averaged.
* Rationale: Script 13 rejected the first explanation (more within person noise for sex): the within
  person share of prediction error is similar for both targets (about 10 to 15 percent). The
  assistant's reading of the predictions suggests instead that resting state is the most informative
  single recording for age while all recordings are about equally informative for sex; this script
  makes that comparison of record.

## D046 Filterbank covariance model

* Date: 2026-10-06 | Status: Accepted (Osmar, 2026-10-09)
* Decision: Second classical representation (D024). Average reference, 19 channel subset approximating
  10-20 positions on the EGI HydroCel 129 net, seven bands (1 to 4, 4 to 8, 8 to 10, 10 to 13, 13 to
  20, 20 to 30, 30 to 40 Hz), eyes open and eyes closed separately, Ledoit Wolf shrinkage covariance,
  matrix logarithm (log Euclidean), upper triangle with off diagonal terms scaled by sqrt(2): 2,660
  features. Same people and segment rules as script 03; same ridge pipeline, training subsets and test
  set as scripts 04 and 10, for age and sex (script 16).
* Alternatives: Riemannian tangent space at a mean estimated on the training subset (stronger in
  some benchmarks but requires fitting a reference inside each resample); all 129 channels
  (8,385 features per band and condition).
* Rationale: Adds spatial (between channel) information that per channel spectra ignore, as in the
  best classical pipelines of the EEG brain age benchmark, while staying fast and leak free.

## D047 Deep learning environment

* Date: 2026-10-06 | Status: Accepted (Osmar, 2026-10-09)
* Decision: A second environment, `.venv-dl` (Python 3.12, not in git), for the deep network only.
  PyTorch and torchaudio are installed first from the CUDA 12.8 index (PyTorch 2.11.0+cu128 verified
  on the NVIDIA GeForce RTX 5080 with sm_120 support on 2026-10-06), then `requirements-dl.txt`
  (braindecode and the analysis packages). Exact versions of record: `requirements-dl.lock.txt`.
* Rationale: The RTX 50 series needs PyTorch 2.7 or later built for CUDA 12.8; Python 3.12 has the
  most reliable GPU wheels on Windows. Installing torchaudio from the same index first prevents pip
  from replacing the GPU build of PyTorch with a CPU only build from PyPI.

## D048 Window cache for the deep network

* Date: 2026-10-06 | Status: Accepted (Osmar, 2026-10-09)
* Decision: Script 18 cuts the eyes open and eyes closed segments of script 03 into non overlapping
  4 s windows (400 samples at 100 Hz), average reference, the same 19 channels as the covariance
  model, signals in microvolts divided by 50 and clipped to plus or minus 20 (float16 cache).
* Alternatives: all 129 channels (cache of about 18 GB in float16); per recording standardization
  (removes amplitude differences between people, which carry age and sex information).

## D049 Deep network training protocol

* Date: 2026-10-06 | Status: Accepted (Osmar, 2026-10-09)
* Decision: braindecode ShallowFBCSPNet, one output; AdamW with learning rate 0.000625 and no weight
  decay, cosine annealing, batch size 256, a fixed 35 epochs (no early stopping, so no training people
  are held out for validation); age: L1 loss on age standardized with the training people's mean and
  SD; sex: binary cross entropy. A person's prediction is the mean over their windows. People: the
  first 10 resamples of each N of script 04; two random starts per subset (seeds 1 and 2). Test: the
  fixed 600 person test set. The summary splits the variance across runs into participant sampling
  and random start components.
* Alternatives: early stopping on a person grouped validation split (reduces training N, which would
  confound the learning curve); Deep4Net (can be added after ShallowNet).
* Evidence: sandbox check on synthetic data (CPU): the network learns (MAE falling from 3.6 to 0.87
  years between N = 20 and 100 at 15 epochs); pipeline test only, not of record.

## D050 Paired model comparison

* Date: 2026-10-06 | Status: Accepted (Osmar, 2026-10-09)
* Decision: Script 17 compares models trained on identical people against ridge on spectra:
  paired differences per resample, ratio of spreads, collapse rates, and people equivalents on the
  reference curve (bootstrap). It includes the deep network when script 19 results exist (seeds
  averaged within each resample), so it is rerun after script 19.

## D051 Deep network variants: ShallowNet at full depth, and Deep4Net

* Date: 2026-10-08 | Status: Accepted (Osmar, 2026-10-09)
* Decision: Script 19 gains `--variant NAME`, which applies overrides from config `deep_variants`
  and writes to `outputs/19_deep_learning_curves/NAME/`. Two variants: `shallow_r100` (ShallowNet,
  all 100 resamples of script 04, two random starts, so the same depth as the ridge models) and
  `deep4_r10` (braindecode Deep4Net, 10 resamples, two random starts, learning rate 0.01 and weight
  decay 0.0005 as in the braindecode reference settings, temporal pooling of length and stride 2 so
  that four blocks fit 400 samples). All other settings as D049. The first ShallowNet run of record
  (10 resamples) stays in the base folder unchanged; its resamples 0 to 9 use the same seeds as
  `shallow_r100`, so the overlap is also a reproducibility check on the GPU.
* Rationale: The first run showed ShallowNet worth two to three times the participants at N = 50 to
  200 for age, but with 10 resamples against 100 for ridge; Deep4Net tests whether a higher capacity
  network needs more people. Training took 27 minutes for 240 runs, so full depth is affordable.
* Evidence: `outputs/19_deep_learning_curves/summary.tsv`; `outputs/17_model_comparison/comparison.tsv`.

## D052 Channel control for the model comparison

* Date: 2026-10-08 | Status: Accepted (Osmar, 2026-10-09)
* Decision: Script 20 refits the spectral ridge model on the script 03 features of the 19 channel
  subset only (the channels used by the covariance model and the deep network), on the training
  subsets and test set of script 04, for age and sex. Script 17 reports it as `spectra19_ridge`.
* Rationale: The spectral model used 129 channels and the other two models 19, so part of the
  spectral model's advantage at N = 1,000 for age could be channel count rather than representation.

## D053 Deep4Net with the learning rate chosen inside each training set

* Date: 2026-10-09 | Status: Accepted (Osmar, 2026-10-09)
* Decision: New script 19 variant `deep4_tuned` (Deep4Net, 10 resamples, two random starts, weight
  decay 0.0005, all else as D049 and D051). Within every run, the training people are split into a
  tuning part (80 percent) and validation people (20 percent, at least 2, stratified on the target by
  sorting people on age or sex and drawing one per block; the split depends only on N and resample,
  so both random starts see the same split). One network per learning rate in 0.01, 0.003, 0.001,
  0.0003, 0.0001 is trained on the tuning people for the fixed 35 epochs and scored on the validation
  people with person predictions (mean over windows): L1 in years for age, binary cross entropy for
  sex. The best learning rate is then used to retrain on all training people, so the final model
  sees all N people, as in every other model. The test set plays no part in the choice. Results
  record the chosen rate and the five validation losses; `lr_selection.tsv` counts the choices. Script
  17 reports the variant as `deep4net_tuned`; the fixed rate run (`deep4net`) stays as a sensitivity
  result. Without `lr_grid` the script trains exactly as before (sandbox check: identical results).
* Alternatives: (A) report Deep4Net with the reference learning rate only (its age curve is not
  monotone: median MAE 3.85 years at N = 100 against 2.70 at N = 50, with training loss still 0.5 to
  0.8 SD, which points to optimization failure rather than a property of the data); (C) drop Deep4Net;
  choosing the rate on the test set (leaks test information); early stopping on the validation people
  (adds a second tuned quantity; the fixed 35 epochs are kept for comparability with D049).
* Rationale: A learning curve for a network trained with an unsuitable learning rate measures the
  optimizer, not the value of additional people. Choosing the rate inside each training set keeps the
  comparison fair to ridge, which also chooses its penalty from training data only (D025). The
  choice itself gets noisier at small N (4 validation people at N = 20), which is part of what a
  practitioner with N people faces and is reported, not hidden.
* Cost: about five times the fixed rate run (30.5 minutes for 240 runs on the RTX 5080), so about
  2.5 hours.
* Open point: ShallowNet keeps its fixed reference rate (it trained stably: monotone curves at every
  N); applying the same selection to ShallowNet is possible later at about 20 hours for 100 resamples.
* Evidence: `outputs/19_deep_learning_curves/deep4_r10/results.tsv` (fixed rate run of record);
  sandbox smoke test of `deep4_tuned` on synthetic data (pipeline only, not of record).
* Outcome (run of record, commit b78cdc6): choosing the learning rate did not make Deep4Net reliable
  for age (mean MAE 3.08 at N = 20, 3.04 at 100, 1.89 at 1,000, with 95 percent of runs between 1.58
  and 2.37 at N = 1,000); at N = 100 and above the random start component of the variance exceeds the
  participant sampling component. The rate chosen at N = 1,000 was 0.01 in all 20 age runs, so the
  reference rate was not the cause. For sex the tuned runs were worse than the fixed rate at small N
  (AUC 0.81 against 0.86 at N = 100). Decision (Osmar, 2026-10-09): both Deep4Net runs are reported
  as supplementary results (a higher capacity network trained with a standard protocol did not give
  reliable age models in these data); no further GPU time on Deep4Net.
  Evidence: `outputs/19_deep_learning_curves/deep4_tuned/` (summary.tsv, lr_selection.tsv);
  `outputs/17_model_comparison/comparison.tsv`.

## D054 Single study reliability of record

* Date: 2026-10-09 | Status: Accepted (Osmar, 2026-10-10)
* Decision: Script 21 writes the single study statistics of every learning curve model (ridge on
  spectra, 129 and 19 channels; ridge on covariance; ShallowNet; Deep4Net) from their per study
  results, without model fitting: for every (model, target, N) the mean, SD, 2.5 and 97.5
  percentiles, and for age the share of studies worse than predicting the training people's mean
  age and the share with negative test R2; for sex the share with AUC at or below 0.5; for ridge
  models the collapse share (D037). A study is one training set for ridge models and one trained
  network (one resample and one random start) for deep networks, because a single study trains one
  network.
* Rationale: The manuscript skeleton quoted shares computed by the assistant outside any script;
  Osmar decided (2026-10-09) that such numbers must come from a script of record.
* Evidence: sandbox run on the results files of record reproduces the assistant's earlier figures
  (spectral ridge, age: 25 percent worse than the mean at N = 20, 71 percent negative R2).

## D055 Window cache for every Tier 1 recording

* Date: 2026-10-09 | Status: Accepted (Osmar, 2026-10-10)
* Decision: Script 22 cuts every Tier 1 recording of script 05 that belongs to a training pool or
  test set person into windows with the rules of D048 (average reference, 19 channels, 4 s non
  overlapping windows, divided by 50 and clipped at 20), using the task periods of script 05
  (resting state: eyes open and eyes closed segments; movies: video_start to video_stop). Resting
  state is cut again rather than taken from script 18, so that inclusion follows script 05 (one
  training pool person has no resting state windows in script 18). The cache is written
  sequentially (about 7 to 8 GB).
* Evidence: sandbox run on five real participants: the resting state windows are byte identical to
  the script 18 cache of record for both people checked (65 windows each); movie windows per
  recording: 42, 29, 40 and 50 (DespicableMe, DiaryOfAWimpyKid, FunwithFractals, ThePresent).

## D056 ShallowNet version of the task diversity experiment

* Date: 2026-10-09 | Status: Accepted (Osmar, 2026-10-10)
* Decision: Script 23 trains ShallowNet (settings of D049, unchanged) on exactly the training sets of
  script 06 (same people and same tasks per (N, resample, K)), first 30 resamples (D023 minimum),
  one random start per training set, age and sex. The initial weights depend on the seed, N and
  resample but not on K, so the K arms of a training set start identical and differ only in their
  data. Evaluations as for the ridge models: (a) the fixed test set on resting state, (b) test people
  with every Tier 1 task, resting state alone and the average over the K recordings (sex predictions
  averaged as logits). Fixed 35 epochs, so more recordings also mean more parameter updates, which
  if anything favours the K > 1 arms. Resumable, ordered resample by resample.
* Alternatives: two random starts (doubles the run time; the random start component was already
  estimated in D051 and is small against participant sampling except at N = 1,000 for age); 50
  resamples as in script 06 (about 7.5 hours instead of 4.5); a fixed number of updates per arm
  (would give K = 1 more passes over each window and complicate the comparison with ridge).
* Rationale: The task question is the central question of the paper; ShallowNet was the strongest
  model for age at N = 50 to 200 and for sex at most N (D050, script 17), so the conclusion must be
  checked with it.
* Evidence: sandbox runs on synthetic data (CPU): pipeline, resumption, and outputs checked; not
  evidence about EEG.

## D057 Exchange rate statistics for the ShallowNet task experiment

* Date: 2026-10-09 | Status: Accepted (Osmar, 2026-10-10)
* Decision: Script 24 computes, from script 23 with seeds averaged within each training set, the
  statistics of D038, D039 and D043 for both targets: people equivalents for (a) and for the
  averaged protocol (b) with 2,000 bootstrap replicates, paired differences between K and K = 1 on
  identical people, and minutes needed to reach the accuracy targets of config with the ratio to rest
  only.

## D058 Cost model implementation (completes D030)

* Date: 2026-10-10 | Status: Accepted (Osmar, 2026-10-10)
* Decision: Script 25 implements the cost model sensitivity of D030 without model fitting. A design of
  N people with K recordings costs N (c + m_K), with m_K the mean recording minutes per person of the
  training sets of record and c the fixed cost of one person (recruitment, consent, scheduling, cap
  preparation, compensation) expressed in minutes of recording. At equal accuracy it is compared with
  the rest only design of PE people (the people equivalent of record, scripts 08, 12 and 24), giving
  the cost ratio N (c + m_K) / (PE (c + m_1)) on a grid of c (config cost_model, 0 to 480 minutes), the
  break even person cost c* = (N m_K - PE m_1) / (PE - N) (none when PE <= N), and the largest
  possible saving through the ceiling ratio N / PE. Intervals follow from the bootstrap interval of the
  people equivalent. Cells whose people equivalent lies outside the rest only curve (all K at the
  largest N) are flagged and not estimated. For question (b) the extra minutes for every person
  assessed later are reported but not included in the ratio.
* Alternatives: a cost per task that includes instructions and breaks (adds a free parameter; the
  minutes of record already include each task's full period); money units (depend on the site).
* Rationale: The ShallowNet task experiment (script 24) showed that extra recordings can be worth a
  fraction of a person (up to about 1.5 people per person), so whether they are worth recording
  depends on what a person costs relative to a minute of EEG; the break even cost expresses that
  dependence in one number that a study planner can compare with local costs.
* Evidence: sandbox run on the outputs of record: break even 0.5 to 107 minutes (ridge, sex) and 6 to
  178 minutes (ShallowNet, age, up to N = 400, one outlier cell); no break even in 7 of 16 estimable
  cells for ridge and age.

## D059 Manuscript figures and tables from one script

* Date: 2026-10-10 | Status: Accepted (Osmar, 2026-10-10)
* Decision: Script 26 draws every main and supplementary figure and writes the main tables
  (TSV, plus `tables.md` for drafting) from outputs of record only, without model fitting or new
  statistics; its manifest lists the hash of every file read. The slices it shows (task alignment,
  N for the cost figure, the age coverage figure and the tables) live in config `figures`. Main
  figures use the indicator alignment; the taskwise alignment goes to the supplement. Colors: one
  fixed categorical order per model (the same model has the same color everywhere) with a distinct
  marker per model, and a single hue ramp for the number of recordings K; both checked with a
  palette validator (all checks pass; three categorical colors are below 3:1 contrast on white, so
  every series also carries a marker and a legend entry).
* Alternatives: figures drawn by each analysis script (already exist, but styles and slices differ
  and they cannot be combined into panels); figures drawn by hand from the tables (not reproducible).
* Evidence: sandbox run on the outputs of record; every figure inspected for label collisions.

## D060 Fix: comma separated task lists in the download script

* Date: 2026-10-10 | Status: Accepted (Osmar, 2026-10-10)
* Decision: `scripts/00d_download_hbn_l100_tasks.ps1` now splits every `-Tasks` and `-Releases`
  element on commas. Called through `powershell -File`, a list such as
  `surroundSupp,contrastChangeDetection` arrives as a single string, so the include pattern matched
  no file and the Tier 2 download of 2026-10-10 fetched nothing (empty checksum file). The Tier 1
  download used the default task list and was not affected.
* Evidence: `data/checksums/hbn_l100_tier2_sha256.tsv` of 2026-10-10 (header only, not committed).

## D061 Task period and run pooling for the active Tier 2 tasks

* Date: 2026-10-10 | Status: Accepted (Osmar, 2026-10-10)
* Decision: Script 27 computes the shared features of D034 for surroundSupp and
  contrastChangeDetection. Task period: one segment per block, from the block start marker
  (`surroundSuppB<n>_start`, `contrastChangeB<n>_start`) to the last task event of the block plus
  2.4 s (surroundSupp, the stimulus duration) or 2.0 s (contrastChangeDetection); a block ends early
  at the first event that belongs to another task (video markers, other tasks' block starts), because
  some recordings run on into the next task. Breaks between blocks are excluded. A person's runs of a
  task (two for surroundSupp, three for contrastChangeDetection) are pooled into one recording: the
  median is taken over every Welch window of every run, so each task gives one feature vector per
  person, as resting state and the movies do. A task is included when every run is flagged available
  in the inventory, all runs are on disk and readable, and the pooled period lasts at least 60 s.
* Alternatives: one recording per run (would let a task count two or three times toward K); the whole
  file as the task period (includes breaks and, in some files, the following task).
* Evidence: event files of the metadata clones (assistant, sandbox): every sampled run gives a non
  empty period (1,038 surroundSupp runs, median 220 s; 1,200 contrastChangeDetection runs, median
  172 s); 261 contrastChangeDetection files hold two or three blocks. Sandbox run on three real
  participants: 440 s (two runs) and 513 to 684 s (three runs) per person; a movie feature vector
  recomputed with the same code is identical to the script 05 value of record (five checked entries).

## D062 Tier 2 task experiment: random draws and the passive against active contrast

* Date: 2026-10-10 | Status: Accepted (Osmar, 2026-10-10)
* Decision: Script 28 runs the ridge task experiment on the seven task pool (people outside the test
  set with all seven recordings, about 1,000) for age and sex, indicator alignment only (the two
  alignments agreed in Tier 1), N = 25 to 800, 50 resamples. For every N and resample the same people
  enter (1) the random design, resting state plus K minus 1 tasks drawn from the other six, K = 1, 2,
  3, 5, 7, and (2) the fixed design at K = 3: resting state plus two of the four movies (passive,
  drawn at random) against resting state plus both active tasks (active). The inner cross validation
  folds are the same for every design and K of a resample. Questions (a) and (b) as in scripts 06,
  07 and 11; question (b) uses the test people with all seven recordings (about 280).
* Alternatives: random draws only (comparable with Tier 1, cannot separate kinds of task); fixed
  contrast only (no extension of the K curve).
* Rationale: The fixed contrast is the direct test of whether recordings of a different kind (active
  tasks with stimuli and responses) carry information that passive recordings do not.

## D063 Exchange rates for the Tier 2 experiment

* Date: 2026-10-10 | Status: Accepted (Osmar, 2026-10-10)
* Decision: Script 29 computes, from script 28: people equivalents for every design on the rest only
  curve of the same people (questions a and b, 2,000 bootstrap replicates), paired differences of
  every design against rest only, the paired active against passive difference with its SE and the
  share of resamples where active is better, the difference in recording minutes between the two
  fixed designs (the active tasks are longer), and minutes needed to reach the accuracy targets.
  The people equivalent computation is shared in `physioml.curves.people_equivalent`.

## D064 Tier 2 outputs from an incomplete download are void; download guards

* Date: 2026-10-10 | Status: Accepted (Osmar, 2026-10-11)
* Decision: The outputs of scripts 27 to 29 committed on 2026-10-10 (commits 9a7dbc3 to e9a95fa)
  were computed while the Tier 2 download had fetched release R1 only (192 recordings included, 3,019
  excluded for runs missing on disk; pool of 70 people instead of about 1,000). They are void and are
  replaced by the reruns after the download has finished; the voided commits stay in the history.
  Script 27 now refuses to start unless `data/checksums/hbn_l100_tier2_sha256.tsv` lists files (the
  download script writes it only at the very end), records that file's hash as an input, and stops
  without writing outputs when more than 2 percent of the recordings flagged available have runs
  missing on disk (config tier2.max_missing_share).
* Evidence: `outputs/27_features_active_tasks/exclusions.tsv` and `outputs/28_task_diversity_tier2/
  run_manifest.json` of commits 54cb48f and 3df1e6f; file counts on disk (surroundSupp recordings in
  R1 only); sandbox test of the new guard (stops with 2 of 8 recordings missing).

## D065 Figure 1 and the Tier 2 figure

* Date: 2026-10-11 | Status: Proposed
* Decision: Script 26 also draws Figure 1, a schematic of the design (N training people with K
  recordings, the model fit on training people only, the two test arms (a) and (b), and the
  comparison at equal accuracy), and Figure 9, the Tier 2 result: gain over rest only of rest + 2
  movies, rest + 2 active tasks and all seven recordings, for both targets and both questions, with
  95 percent intervals (from `outputs/29_exchange_rate_tier2/paired_differences.tsv`). The three
  Tier 2 series get their own colors (violet, red, aqua, checked as a set with the palette validator,
  all pairs) plus distinct markers and line styles, because the model colors already have meanings.
* Also supplementary Figures S2 (task alignment sensitivity, scripts 08 and 12) and S3 (question b for
  every K, ridge and ShallowNet, scripts 08, 11 and 24).
* Numbering (added 2026-10-11, while still Proposed): figures are numbered in the order of their
  first citation in the draft, as journals require. The Tier 2 figure becomes Figure 6 (its results
  section follows the measurement side), so mechanism, age coverage and model families become Figures
  7, 8 and 9; supplementary figures become S1 task alignment, S2 measurement side for every K, S3
  Deep4Net. Script 26 file names follow the new numbers. Content of every figure is unchanged.
* Evidence: sandbox run on the outputs of record; all four figures inspected for collisions.

## D066 Ridge task experiments refitted to keep every test prediction

* Date: 2026-10-14 | Status: Proposed
* Context: Review of the 2026-10-11 draft (internal, 2026-10-13): the intervals of record resample
  training sets only, with the fixed test set held constant, so they leave out the uncertainty from
  which test people were drawn. Resampling test people needs each test person's prediction, which no
  output of record keeps.
* Decision: Script 30 refits the ridge task experiments on exactly the training sets of record
  (subsets of scripts 06 and 28), with the same features, indicator alignment, regularization grid
  and inner folds (age with the fold seeds of scripts 06 and 07, sex with those of script 11, Tier 2
  with those of script 28), and keeps every prediction: resting state of every test person (set a)
  and every tier recording of the test people with all recordings (set b). It checks that its
  metrics reproduce scripts 06, 07, 11 and 28 (reproduction_check.tsv). It also tabulates where the
  chosen ridge strength fell (lower grid edge, interior, collapse of D037) with the accuracy of each
  class, for these fits and for scripts 04 and 10 (alpha_edges.tsv).
* Alternatives: add a prediction option to scripts 06, 07, 11 and 28 and rerun them (four reruns of
  outputs of record, more churn); the taskwise_z alignment as well (supplementary only; doubles the
  run time).
* Evidence: sandbox runs (assistant): Tier 1 and Tier 2, N up to 100, 8 resamples; largest
  difference from the outputs of record 1.3e-11 (MAE), 1.1e-16 (AUC), identical ridge strengths.
  Learning curves (from the outputs of record): at N = 20 the lower grid edge was chosen in 24
  percent of age fits and 16 percent of sex fits, but those fits were as accurate as interior ones
  (age MAE 2.66 against 2.68; sex AUC 0.78 against 0.74); the poor small studies are the collapsed
  fits (MAE 2.74, AUC 0.58).

## D067 Paired and two level uncertainty; protocols A, B and C

* Date: 2026-10-14 | Status: Proposed
* Decision: Script 31 recomputes people equivalents and contrasts under three bootstrap schemes,
  2,000 replicates each (config uncertainty): (1) train_unpaired, the scheme of record (design and
  reference resampled independently, test fixed), kept as the comparison; (2) train_paired, one
  resample draw shared by every cell, so a design and its reference keep their pairing; (3)
  train_test_paired, as (2) plus one bootstrap draw of the fixed test set per replicate, shared by
  every cell (question b people are the drawn people with every recording). Scheme 3 needs per
  person predictions (script 30; ShallowNet only through the variants of D070). Question b is split
  into protocols on the same b test people: A (K = 1, resting state), B (trained on K recordings,
  test person gives resting state), C (trained on K, test person gives the same K, predictions
  averaged; the protocol of record). Contrasts B minus A (training recordings), C minus B (assessment
  recordings) and C minus A (whole protocol), and Tier 2 active minus passive. Every people
  equivalent interval reports the share of replicates outside the reference grid; above 2.5 percent
  it is flagged censored (a bound, not an estimate). The spread of single studies is reported apart
  from the interval of the mean (study_spread.tsv).
* Alternatives: refitting on bootstrap resamples of the training pool (would also capture the
  uncertainty from the finite pool, but needs thousands of new fits per cell); intervals from 1.96 SE
  (current figures; not paired across the reference curve).
* Limitation: none of the schemes resamples the training pool itself, so all intervals are
  conditional on the pool. At large N the training sets overlap heavily (800 of 1,001 people), which
  this conditioning makes explicit rather than solves.
* Evidence: sandbox (assistant) on the ShallowNet outputs of record: point estimates equal script 24
  (largest difference 1e-11); scheme 1 reproduces the intervals of record (age, K = 5, N = 200: 212 to
  304 against 209 to 302); scheme 2 is narrower (222 to 301); censoring flags fire at N = 25 and 800.
  Weighted AUC checked against explicit duplication of bootstrap draws (difference 0).

## D068 Deployment volume in the cost model

* Date: 2026-10-14 | Status: Proposed
* Decision: Script 32 adds the people measured after training to the cost model of D030 and D058 for
  protocol C: cost C = N (c + m_K) + T t_K, cost A = PE_C (c + m_1) + T t_1, with t_K and t_1 the
  measured recording minutes per assessed person (question b test people, the K tasks of each
  training set). C is cheaper while T is below T* = [PE_C (c + m_1) minus N (c + m_K)] / (t_K minus
  t_1), zero when C does not save at training. Reported per person cost of config cost_model, with the
  interval and censoring flag of the people equivalent from script 31 (scheme 3 for ridge, scheme 2
  for ShallowNet). The break even person cost at T = 0 must equal script 25 (checked). Question a
  needs no extension: its assessment protocol is identical in both designs.
* Evidence: sandbox (assistant): ShallowNet c* at T = 0 equal to script 25 (largest difference 4e-13).

## D069 Complete case comparison

* Date: 2026-10-14 | Status: Proposed
* Decision: Script 33 compares people with and without every recording of each tier, within the
  learning curve sample (script 03) and separately for the training pool and the test set (script 04):
  age, share female, usable resting state minutes (SMD) and release (chi square, Cramer's V); counts
  of exclusion reasons per task (scripts 05 and 27); and the accuracy of the rest only models of
  script 30 on complete against incomplete test people, overall and within the age bands of config
  age_coverage.test_bands.
* Evidence: sandbox (assistant): release differs strongly between complete and incomplete people
  (Cramer's V 0.32 to 0.48; R10 is 3 percent of Tier 2 complete people against 28 to 29 percent of
  the incomplete); age SMD up to 0.20 (Tier 2 training pool). In a reduced sandbox run (N up to 100,
  8 resamples), Tier 2 complete test people were predicted better (age MAE 0.25 to 0.32 years lower,
  sex AUC 0.04 to 0.05 higher); part of this follows their age mix. Not of record.

## D070 ShallowNet task experiment: matched updates, matched windows, and kept predictions

* Date: 2026-10-14 | Status: Proposed
* Context: D056 kept a fixed 35 epochs, so a K = 5 arm made about 3.5 times the parameter updates of
  its K = 1 arm; the review asks which part of any gain is more data, more variety of recordings, or
  more optimization.
* Decision: Script 23 gains `--variant NAME` (config deep_task_variants), writing to
  `outputs/23_deep_task_diversity/NAME/`; without it the run of record is unchanged. `fit` gains an
  optional `max_steps`; without it training is unchanged (sandbox: identical results, bit for bit,
  to the committed code). Variants, all keeping every test prediction in the layout of script 30:
  `with_predictions` (the protocol of record, for scheme 3 of D067); `steps_matched` (every K arm gets
  exactly the updates of its K = 1 arm); `windows_matched` (every training person contributes as many
  windows as their resting state recording, split as evenly as possible across the K recordings, so
  data volume and updates match the K = 1 arm and only the variety of recordings changes). Same
  training sets, resamples (30), seed and initial weights as D056; the K = 1 arm of every variant is
  identical to the run of record.
* Alternatives: give the K = 1 arm the updates of the K arm instead (more passes over the same
  resting state windows; tests overfitting rather than the value of recordings); duration matched by
  dropping whole recordings (changes K, not variety at fixed volume).
* Cost: about 4.4 hours (with_predictions) and about 2.2 hours for each matched variant on the RTX 5080.
* Evidence: sandbox (assistant, synthetic windows, CPU, smoke): base and with_predictions identical to
  the committed code; K = 1 arms of both matched variants identical; updates and windows matched as
  specified; script 31 reads the predictions (layout check, largest difference 2e-15).

## D071 Duration matched test protocol for question b

* Date: 2026-10-14 | Status: Proposed
* Context: Second review of the draft (external AI review, 2026-10-14): the gain from averaging a
  test person's recordings (protocol C, clear for sex) could come from more test minutes rather than
  from more kinds of recording.
* Decision: Every script 23 variant that keeps predictions (D070) also scores a duration matched
  test protocol on the same fitted networks, at no extra training cost: each question b test person
  gives as many 4 s windows as their resting state recording has, split as evenly as possible across
  the K recordings of the training set (the rule of D070 windows_matched, drawn at random within a
  recording; the same windows for age and sex), and the prediction is the mean over those windows.
  At K = 1 this is resting state alone. Script 31 adds its people equivalent (b_Cmatched) and two
  contrasts: Cmatched minus A (variety of recordings at equal test minutes) and C minus Cmatched (the
  extra test minutes of protocol C). The with_predictions variant therefore becomes the main source
  for this control on the protocol of record and should be run, not left optional.
* Alternatives: a longer resting state recording at test (not available; resting state is about 4.7
  minutes); the ridge version (needs spectra recomputed on time matched segments of every recording,
  a new feature extraction; kept for later if the ShallowNet result warrants it).
* Evidence: sandbox (assistant, synthetic windows, CPU, smoke): base and with_predictions results
  identical to the committed code; the matched protocol equals resting state at K = 1 (difference 6e-8,
  float32 averaging order); stored predictions reproduce the reported metrics (difference 9e-16);
  script 31 reads them and reports the new contrasts.

## D072 Runs of 2026-10-14 to 2026-10-17: provenance note and script 32 fix

* Date: 2026-10-17 | Status: Proposed
* Provenance: scripts 30, 31 and 33 and the three script 23 variants ran from commit d593b0d. Their
  manifests flag uncommitted changes because the runs went in parallel and each saw the others'
  new, untracked output folders; every listed path is under outputs/, and no code or configuration
  changed between d593b0d and the end of the runs. Proposed: accept these outputs as of record with
  this note; scripts 31, 32 and 33 (minutes each) are rerun after the outputs are committed, so their
  manifests are clean.
* Fix: script 32 failed on the new ShallowNet sources of script 31. It now prices ridge, the
  ShallowNet run of record, and its rerun with predictions (same training sets and minutes, two level
  interval); the matched variants change the data by design and are not priced. Sandbox: c* at T = 0
  equals script 25 (largest difference 4e-13).
* Repository: the per fit prediction files of the script 23 variants (outputs/23_deep_task_diversity/
  NAME/predictions/) are ignored by git; their consolidated predictions_tier1.npz is kept.
* Checks of record: script 30 reproduces scripts 06, 07, 11 and 28 (largest difference 4e-13, same
  ridge strengths); script 31 point estimates equal scripts 08, 12, 24 and 29 (largest 2e-11).

## D073 ShallowNet: recordings against training updates

* Date: 2026-10-17 | Status: Proposed
* Context: D070 showed that the ShallowNet gain from extra recordings on the training side (people
  equivalent per person 1.00 to 1.46 for age and 1.26 to 1.33 for sex, K = 5, N = 100 to 400)
  vanishes when every K arm gets the updates of its K = 1 arm (0.46 to 0.67 and 0.81 to 0.94) or
  the same windows per person (0.37 to 0.56 and 0.77 to 0.90). Open: is the run of record's gain
  due to the recordings, or to the about 1.6, 2.2 and 3.4 times as many updates of the K = 2, 3 and
  5 arms, which would also help a resting state only network that is undertrained at 35 epochs?
* Decision: Script 23 variant `rest_long`: for every training set of K > 1, train ShallowNet on the
  resting state windows of the same people with exactly the updates its K arm made in the run of
  record (same initial weights, seed and schedule shape; predictions kept as in D070 and D071).
  Script 34 combines it with the `with_predictions` rerun and reports, with the schemes of D067:
  (1) recordings_at_equal_updates, the K arm against resting state trained for the same updates
  (the value of the recordings with optimization held equal); (2) longer_training_of_rest, resting
  state with the K arm's updates against the run of record at K = 1 (what the updates alone are
  worth). If (2) is large and (1) is near or below one person, the record's ShallowNet task gain is
  an optimization effect and the ShallowNet learning curves at 35 epochs understate the network at
  small N; both would be stated in the paper.
* Alternatives: a full early stopping protocol on validation people (changes the training N, D049);
  tuning epochs per N (more GPU time; the paired design here answers the question directly).
* Cost: about 3.5 to 4 hours on the RTX 5080 (rest windows only, but 1.6 to 3.4 times the updates).
* Evidence: sandbox (assistant, synthetic windows, CPU, smoke): update counts equal those of the K
  arms of record; the run of record unchanged (identical results and task labels); script 34
  contrasts equal the direct per training set differences.
* Outcome (runs of record, commits 215b48a and c84da37; people equivalent per person, K = 5,
  N = 50 to 400, two level intervals of D067): resting state alone trained for the updates of the
  K = 5 arm was worth 1.06 to 2.0 people for age and 1.12 to 1.59 for sex (above one at most N
  for age), so ShallowNet at 35 epochs is undertrained. At equal updates the five recordings were
  worth 0.78 to 0.92 resting state people for age (below one at N = 50 and 400) and 1.05 to 1.15
  for sex (every interval includes one); averaging them at test (protocol C) was worth 0.47 to
  0.61 for age and 1.44 to 1.69 for sex (intervals include one). The ShallowNet training side gain
  of the run of record came from the extra updates, not from the recordings.

## D074 ShallowNet learning curves with longer training

* Date: 2026-10-18 | Status: Proposed
* Context: D073 showed that ShallowNet at the reference 35 epochs is undertrained: resting state
  alone trained 3.4 times longer was worth 1.06 to 2.0 people for age. The model family comparison
  (ShallowNet against ridge, Figure 9, Table 3, scripts 17 and 21) uses the same 35 epoch curves and
  so understates the network.
* Decision: Three script 19 variants with 70, 140 and 280 epochs (config deep_variants
  shallow_e70, shallow_e140, shallow_e280), all other settings of D049 unchanged: the first 30
  resamples of script 04, one random start (seed 1, so the initial weights equal those of the 35
  epoch run for the same resample), cosine schedule over the longer run. Script 35 compares the four
  schedules on identical people and initial weights (gains with bootstrap intervals over training
  sets, and the final training loss). Scripts 17 and 21 pick the variants up through config
  model_comparison.deep_sources and are rerun.
* Prespecified use, fixed before any result is seen (to avoid choosing a schedule on the test set):
  the paper's model family comparison reports ShallowNet at 280 epochs as primary, with 35, 70 and
  140 shown as the path to it. If the gain from 140 to 280 epochs is not small (its interval
  excludes zero at most N), the text states that the network had not converged even at 280 epochs.
  The task experiment of record stays at 35 epochs; its conclusions rest on the matched comparisons
  of D070 and D073.
* Alternatives: early stopping on validation people (reduces the training N, D049); choosing the
  number of epochs inside each training set as in D053 (about five times the cost); a single longer
  schedule (cannot show whether the curve has levelled off).
* Cost: about 8.5 hours on the RTX 5080 (37 minutes per 35 epochs for 30 resamples and both targets).
* Evidence: configuration only for script 19 (the variant mechanism of D051, unchanged); script 35
  tested in the sandbox on shifted copies of the 35 epoch results (gains and intervals as constructed).
* Outcome (runs of record, commits ae11bf8 to 184029c; 30 training sets per N, paired): sex
  converged by 140 epochs from N = 50 (gain from 140 to 280 at most 0.001 AUC); at N = 20 it still
  improved (0.010). Age did not converge at large N: from 140 to 280 epochs MAE fell by a further 0.019
  to 0.028 years at N = 200 to 1,000 (intervals exclude zero), while at N = 50 and 100 longer training
  was slightly worse (0.02 years) and 35 epochs was already about as good as any schedule. Against 35
  epochs, 280 epochs improved age MAE by 0.24 years at N = 20 and 0.08 to 0.12 at N = 200 to 1,000,
  and sex AUC by 0.07 at N = 20 and 0.005 to 0.009 elsewhere. Under the prespecified rule the paper
  reports 280 epochs as primary and states that the age curve had not converged at N = 200 and above.
  At 280 epochs ShallowNet beat ridge at every N (age MAE 1.65 against 1.72 at N = 1,000; the 35 epoch
  run had fallen behind there), worth 75 ridge people at N = 20 and 419 at N = 200 for age, and above
  the ridge grid (more than 1,000) from N = 500 for both targets.

## D075 Draft 2 figures, tables and cost model inputs

* Date: 2026-10-18 | Status: Proposed
* Decision: (1) Script 25 takes its people equivalents and intervals from script 31 (Tier 1, random
  design, questions a and b protocol C; ridge, and ShallowNet through its rerun with predictions),
  using the two level interval of D067 and carrying its censoring flag; question b for age is now
  priced as well. The ShallowNet question a rows stay in the output for completeness but are not used
  in the paper, because D073 showed that their gain came from extra updates. (2) Script 26 is rebuilt
  for draft 2: figures and tables in the order of first citation; intervals are the two level
  intervals of script 31 unless a legend says otherwise; values outside a reference curve (bounds)
  are not plotted and censored intervals have open markers; new figures for the ShallowNet budget
  decomposition (D073), the protocols of question b (D067, D071), the deployment break even (D068)
  and the training schedule (D074); new tables for question b and the complete case comparison
  (D069). The script removes its own previous fig* and table* files before writing, so its folder
  holds only the current draft.
* Evidence: sandbox runs on the outputs of record (with the script 25 change previewed in the
  sandbox); every figure inspected for overlaps and legibility; script 32's check against script 25
  is unaffected (same people equivalents).

## D076 Draft 3: claims, naming, supplement and build

* Date: 2026-10-28 | Status: Proposed
* Context: Reviews of draft 2 (Osmar's own, and two AI reviews, 2026-10-28).
* Decision: (1) Claims: the training side result is stated as a partial, target dependent substitution
  (no measurable value for age; 0.10 to 0.43 of a person for sex with ridge); the equal test minutes
  result (D071) is stated for ShallowNet only, and the ridge sex gain at assessment may reflect variety,
  minutes or both; the age deployment statement follows output 32 (cheaper only with ridge at N = 25
  and 400, below 0.3 and 0.7 assessed people per training person). (2) Sample: the study used 2,664
  people; one Tier 1 training person (sub-[redacted]) met the task experiment resting state rule
  (140 s over the whole recording) but not the eyes closed minimum of the learning curves (86.8 s
  against 95 s), which is why Table S1 shows 1,600 of the 1,601. (3) Naming: questions (a) and (b) are
  called question 1 and question 2 in the manuscript, figures and tables, to avoid confusion with
  protocols A, B and C; code and output columns keep "a" and "b". (4) Script 26: presentation only
  (question names, shorter model labels in Tables 2 to 4 and S3, "not priced" for the ShallowNet break
  even, supplementary table numbering, Figure 1 box and legend spacing); numbers unchanged. (5) The
  supplement is a separate file (manuscript/supplement_v3.md) with Tables S4 (analyses added after test
  results) and S5 (sources); output and decision codes leave the main text. (6) build_draft.py: column
  widths follow content, landscape markers, optional manuscript/reference.docx (8.5 pt tables with
  rules), --fig-dir for previews, no intermediate file left in the repository.
* Alternatives: run the ridge equal test minutes control before submission (preferred by one review;
  open); keep lowercase question letters (collides with protocol letters).
* Evidence: sandbox run of script 26 (sandbox/f26v3) gives tables identical to the outputs of record
  except labels; output 03 exclusions and 05 task pool for the 1,600 against 1,601; output 32 for the
  age deployment values.

## D077 Draft 4: Biomedicines format, participant terminology, new Figure 1

* Date: 2026-11-05 | Status: Proposed
* Context: Target journal Biomedicines (MDPI), special issue "Artificial Intelligence in Biomedical
  Engineering and Precision Medicine"; Osmar's sketch of a new Figure 1 and his request for clearer English.
* Decision: (1) Title "More Participants or More Recordings per Participant? Quantifying the Tradeoff
  in EEG Machine Learning". (2) "Participant" replaces "person/people" in the manuscript, figures and
  table headers ("participant equivalent" replaces "people equivalent"); code and output columns keep
  their names. (3) Figure 1 redrawn in script 26 in four panels (training sample, model, evaluation
  with questions 1 and 2 and protocols A to C, and where participants and recordings are compared,
  with a schematic of the participant equivalent). It states the design as run: the K minus 1 extra
  recordings are drawn at random once per training sample and K (D035), so they are the same for all
  participants of that sample and for the question 2 test participants; the draft 3 figure wrongly
  showed different recordings for different participants. (4) New Table 1 (design of the task
  experiment) and Section 2.1 (study design at a glance). (5) MDPI format: structured abstract of about
  250 words, numbered sections, figures and tables near first citation, numbered references (new
  {{cite}} and {{refdef}} placeholders in build_draft.py), MDPI back matter. (6) Figures saved at 600
  dpi (MDPI recommends at least 600 dpi).
* Evidence: sandbox run of script 26 (sandbox/f26v4b): tables identical to the outputs of record
  except labels; scripts 06, 07 and 28 confirm one draw of extra recordings per (N, resample, K).

## D078 Reserved for future work (omitted)

## D079 Revision audit

* 2026-12-23. Retain the original analyses. In Table 5 display the reference equivalent as N by definition. Script 17 resampled the two inputs independently even for the same model. The archived historical table preserves these intervals for traceability.
* Report the shared scaling in inner validation. The post hoc diagnostic in check_cv.py repeats the first ten script 06 draws for each combination of N = 100, 200, 400 and K = 1, 5 with fold specific scaling. Penalty selection changed in 23 of 60 fits. This check covers only Tier 1 age prediction with resting state at test.

## D080 Full fold-specific scaling sensitivity analysis

* 2026-12-23. Post hoc extension of D079. Retain the original analysis for comparison. Script 36 repeats all 6,600 task indicator fits of script 30, with the original grouped folds, penalty grid, training draws and test participants. Fit scales only on the training part of each fold. Refit with the selected penalty on the whole training sample. Tier 2 shares each eigendecomposition across targets because the original fold seeds coincide. Computation uses float64.
* Repeat script 31 in the separate sensitivity directory with 2,000 replicates per scheme. Script 37 compares predictions, interval endpoints, equivalent participants and recording costs. Report gains as reductions in MAE or increases in AUC. The separate resting state learning curves, alternative alignment and neural networks were outside this diagnostic.
* The penalty changed in 2,345 fits. Of 456 pointwise paired intervals, 35 excluded zero only with fold-specific scaling and nine only with the original procedure. None excluded zero in opposite directions. At N = 400, five recordings improved age prediction under both test conditions with fold-specific scaling. Costs and small differences are sensitive to the procedure. The ranking by training minutes in Tier 1 question 1 was unchanged.

## D081 Corrected task comparisons and acquisition costs

* 2026-12-23 UTC. Post hoc reporting decision after the original analyses, the 60-fit diagnostic, all D080 results and the effect at c = 80 were known. No preregistration is claimed. Preserve D079 and D080 and the archived v1.0.0 results. Emphasize fold-specific scaling for the task indicator experiment because it prevents validation observations from determining scales. Use the corresponding resting arm within each test population for all derived comparisons.
* Script 38 uses paired PE limits and fixed mean times. Show infinite thresholds, pointwise intervals and grid bounds. Reassemble Figures 2 to 5 and S2, Tables 3, 4 and S2 to S6. Retain the secondary resting curves, Figure S1 and Figure 6 as descriptive analyses with original scaling. Table 5 is descriptive on a fixed test set. No inference of paired superiority.

* Revised aggregate cost tables and complete-case accuracy are available under reference/revised. Script 39 formats the corrected plots for print without refitting the models.
