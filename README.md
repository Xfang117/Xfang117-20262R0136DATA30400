# Xfang117-20262R0136DATA30400

**2026952949_FangXi** · DATA304 Big Data Analysis

This project returns ten distinct product IDs for each of 19,858 review groups. The best of the eight Kaggle submissions achieved **Recall@10 of 0.86574**. It combines lexical and dense retrieval, pointwise and listwise product ranking, linked reviews and a soft adjustment for competing queries.

- [Final Kaggle prediction](reference/2026952949_final.csv)
- [PDF report](report/2026952949_report.pdf) and [LaTeX source](report/2026952949_report.tex)
- [All eight submitted rankings](reference/comparisons/) and [recorded Kaggle scores with SHA-256 fingerprints](reference/kaggle_scores.csv)

## Results

| Method ID | How products are ranked | Development Recall@10 | Kaggle Recall@10 |
| --- | --- | ---: | ---: |
| `bm25` | Unigram BM25 | 0.2520 | 0.25551 |
| `lsa` | Dense retrieval with catalog SVD | 0.1325 | 0.15429 |
| `dense_ltr` | Dense encoder with listwise fine-tuning | 0.3475 | 0.51203 |
| `joint_lexical` | Field-weighted lexical cosine | 0.5095 | 0.53409 |
| `fusion` | Fixed lexical and dense fusion | 0.5760 | 0.61657 |
| `metadata` | Product reranking with six boosted tree models | 0.7185 | 0.76936 |
| `history` | Product score plus linked-review evidence | 0.7320 | 0.84328 |
| `final` | History score adjusted for competition across queries | 0.7345 | **0.86574** |

The last column records the public leaderboard results for the corresponding CSVs. It is separate from the metrics computed on the 2,000 labeled development queries. The dataset does not contain hidden test answers. The model does not read leaderboard scores or the reference predictions during training, model selection or prediction.

## Reproduce the results

Start in the root of the extracted repository with **64-bit Python 3.10**. The reference environment used Windows, Python 3.10.0 and PyTorch 2.5.1+cu121 running on CPU. No GPU, pretrained weights, API keys or additional data files are required. Allow 15 GB of free working storage after dependency installation. A full run on the reference machine took roughly 18 minutes and generated about 10.4 GB of intermediate files. Runtime depends on hardware.

### 1. Install the dependencies

Create a virtual environment with `python -m venv .venv`. Activate it with `source .venv/bin/activate` on Linux or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell. Use the following commands on Windows or Linux to install the CPU build and the pinned libraries. To match the PyTorch build used on the reference machine, replace `cpu` with `cu121` in the first command.

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1
python -m pip install -r requirements.txt
```

### 2. Train and predict

```sh
python run.py
```

This command builds the vocabularies, creates the category-stratified split, trains the encoders, constructs candidate lists, fits the rankers, performs local validation, generates the eight submissions and verifies their formats. The POSIX launcher `sh run.sh` and the PowerShell launcher `.\run.ps1` call the same entry point. Both run from the repository root and accept an optional `PYTHON` environment variable to specify the interpreter.

**The selected file is `results/2026952949_final.csv`.** The first column is `query_id`, followed by `item_id_1` through `item_id_10` in descending score order. Each method also writes a complete file at `results/comparisons/<method>/2026952949_final.csv`. The selected file and the `final` method have identical bytes.

### 3. Verify the predictions and reproduce the analysis

```sh
python audit.py
python case_studies.py
```

The audit compares each generated prediction against the archived digest, validates all product IDs and query positions, and recomputes the development metrics from the per-query rank records. It prints transitions between stages, the counts in Figure 2 and the differences between the history and final submissions. It displays the recorded Kaggle scores alongside the local numbers. Only Kaggle can evaluate a new test submission.

The case-study command reads the generated candidate pool and the original reviews and titles. It writes `results/case_studies.json` with the normalized clue counts and ranks for the three development examples in Section 4. The archived version is [here](reference/case_studies.json). This analysis runs after inference and does not participate in scoring.

For a quick check of the packaged files without rebuilding the models, use `python audit.py --out reference`. To repeat only the format checks on generated files, use `python run.py --stage verify`. A single stage can be rerun with `python run.py --stage NAME` after its prerequisites are available. Run `python run.py --help` to see the stage list. The optional flags `--data`, `--cache` and `--out` redirect input, intermediate and result directories. Use the same directories for all steps.

The reference SHA-256 for the final prediction is

```text
5d8963ba2ce74b3b359205c34188ac959ba564aaea822fbf34fcc26dafdb43c5
```

The code fixes Python, NumPy, PyTorch and CUDA seeds at 42, enables deterministic PyTorch algorithms and sets the Python hash seed to 42 for the full pipeline's subprocesses. The second pair of product models uses fixed XGBoost seeds 43 and 44. Other boosted models use 42. Ties resolve by catalog order. Differences between hardware and numerical library builds may affect candidates near a cutoff. The audit checks for an exact match and reports a mismatch if one occurs.

## Data and experimental design

The four XZ files in `data/` contain the unmodified course release. The loader reads them directly. [SHA256SUMS](data/SHA256SUMS) lists the hashes of their **uncompressed** contents. To use a separate uncompressed copy, run `python run.py --data /path/to/project_release1`. If both formats are present in the same input directory, the uncompressed file takes precedence.

| Course file | Role |
| --- | --- |
| `catalog.json` | Full searchable set of 50,000 product listings |
| `train_gold.json` | 20,000 labeled five-review groups and their leaf categories |
| `test_queries.json` | 19,858 unlabeled five-review groups |
| `category_taxonomy.txt` | The 500 category paths used to index category labels |

Only course data enter the models. Unlabeled review text contributes to term frequencies, joint SVD and contrastive training. Supervised product and category targets come from the training groups. The archive includes course data, so share the repository only with authorized recipients.

The development encoder uses 12,000 reference groups. Another 6,000 provide calibration lists for the trees. The development split contains 2,000 disjoint products, and no correct product in this split has a linked history in the reference bank. The three-review diagnostic reuses these products with two disjoint history reviews available for a stratified half. The 50% rate is a controlled test setting. Test overlap is unknown.

The model selection criterion averages Recall@10 over both development protocols. The selected feature-set weights are 0.10, 0.20 and 0.70, and the history multiplier is 0.75. The final fit uses all 20,000 training links for the encoder, calendar estimators and reference bank. It retains the calibration trees and the history classifiers trained on 18,000 split groups.

## Files and outputs

| Path | Purpose |
| --- | --- |
| `run.py`, `run.sh`, `run.ps1`, `common.py` | Execution, seed control, data I/O and submission checks |
| `prepare.py`, `lexicon.py` | Normalization, split, term weights, sparse indexes and hard negatives |
| `encoder.py`, `self_supervised.py`, `retrieve.py` | Dense representations and candidate retrieval |
| `features.py`, `time_model.py`, `context.py`, `bridge.py` | Listing evidence, review timing, vocabulary and category estimates |
| `boost.py`, `history.py`, `competition.py` | Product rankers, linked-review evidence and final adjustment |
| `simulation.py`, `final.py` | Three-review diagnostic, weight comparisons, evaluation and CSV export |
| `audit.py`, `case_studies.py` | Reproducible checks of the quantitative analysis and case studies |
| `reference/` | All scored CSVs, their digests, reported results, local rankings and diagnostics |
| `report/` | The ACM Small report with embedded figures and the four cited research papers listed in its bibliography |

In `dev_rankings.csv` and `mixed_rankings.csv`, a blank method rank indicates that the correct product was absent from that method's top ten. A blank `gold_pool_rank` indicates absence from the shortlist. Otherwise it gives the final rank among all 190 candidates. The file `validation.json` records the development metrics, tuning grids, subgroup results and paired bootstrap intervals. The separate `kaggle_scores.csv` pairs each recorded score with its corresponding prediction's SHA-256 digest.


