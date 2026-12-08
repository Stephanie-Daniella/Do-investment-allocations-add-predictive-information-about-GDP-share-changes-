# Do-investment-allocations-add-predictive-information-about-GDP-share-changes?

Stephanie Daniella Hernandez Prado

Ha Nguyen

Elena Yin

Yuning Bao

## Start Here

Open `START_HERE.html` directly to explore the research design, models, uncertainty, and game-theoretic results on a single page.

The main text retains only the core comparisons, while methodology, robustness analyses, diagnostics, and sources are organized into expandable appendices.

The "中文 / English" option at the top of the page allows users to switch the language of the main text, table headers, appendices, and figures. Offline viewing is supported.

If the browser allows local storage, the last language selection will be remembered. Switching languages will not close previously expanded appendices.

Open `START_HERE.html` in a browser and select 中文 or English at the top. Text, tables, appendices, and embedded figures switch together, without internet access.

`Project.ipynb`: A notebook organized around the same analytical workflow. By default, it loads verified results from actual model runs.

Setting `RECOMPUTE` to `True` allows the models to be fully refitted using the two original CSV files.

## Interactive Project Report

[**Launch Interactive Report**](https://stephanie-daniella.github.io/Do-investment-allocations-add-predictive-information-about-GDP-share-changes-/START_HERE.html)

Explore the research design, statistical models,
uncertainty analysis, and game-theoretic results
directly in your browser. No installation required.

## File Structure

| File or Directory | Description |
|---|---|
| `START_HERE.html` | Bilingual reading interface with embedded figures in both Chinese and English. |
| `Project.ipynb` | Main analytical workflow and execution entry point. |
| `run_project.py` | Single command-line entry point. |
| `data/` | Exact copies of the two original CSV files. |
| `code/` | Modeling, game theory, numerical validation, and presentation code. |
| `analysis/` | Consolidated detailed evidence tables, grouped by models, game theory, data, and validation checks. |

## Integration Summary

The original 73 result tables and metadata files have been consolidated into 23 files grouped by category.

Duplicate presentations have been removed without deleting any unique records. The mapping between the original and consolidated tables, along with data consistency checks, is stored in `appendix/provenance.json`.

The algorithms and core numerical results remain unchanged.

## Installation and Execution

Tested environment: Python 3.12.14.

After extracting the complete package, run the following commands from the project directory:

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

To regenerate the integrated reading page without refitting the models:

```bash
.venv/bin/python run_project.py
```

Regenerating Chinese-language figures requires Chinese fonts installed on the system, such as SimHei, Microsoft YaHei, or Noto Sans CJK.

If Chinese fonts are unavailable, the regenerated reading page will still support switching the language of the main text, while the figures will use the existing English versions.

To rerun the entire analysis from the original data:

```bash
.venv/bin/python run_project.py --recompute
```

On Windows, replace `.venv/bin/python` with `.venv\Scripts\python`.

When using Google Colab, upload and extract the complete package, then navigate to the `STAT562_integrated` directory before running the project.

Uploading the notebook alone does not include the `data/` and `code/` directories.

Execution logs and model checkpoints generated during recomputation are stored in `work/`, while the final consolidated tables are written to `appendix/`.

The original input files will not be overwritten. The default reading mode verifies the SHA256 hashes of the input files to prevent previously generated results from being incorrectly associated with modified data.

## Interpretation of Results

The main analysis is a contemporaneous, retrospective predictive and associational analysis.

All estimated missing values are explicitly flagged. An additional comparison using industry groupings without imputation is also provided.

The conditional bootstrap intervals are based on only four test years and do not support strong conclusions regarding statistical significance.

Variable selection frequencies should not be interpreted as probabilities of statistical significance. Similarly, numerically obtained equilibrium candidates do not represent unique optimal allocations or causal policy benefits.

The following information still needs to be confirmed with the person responsible for data preparation:

- Original Statistics Canada table identification numbers.
- Data download and revision dates.
- GDP price basis and measurement units.
- Definitions of investment status indicators.

This information has not been supplemented with assumptions or unverified details.
