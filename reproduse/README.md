# Do Investment Allocations Add Predictive Information About GDP Share Changes?

**STAT 562 – Final Project**

**Team 2 – University of Alberta**

## 1. Project Overview

This project investigates whether sectoral capital expenditure allocations provide predictive information about changes in provincial GDP shares in Canada and explores investment allocation strategies through a game-theoretic framework.

## 2. Required Files

The following files are required to reproduce the analysis:

- `GDP_Nash_Equilibrium.ipynb` — Main Jupyter notebook containing the complete analysis.
- `Capital_Expenditures_2006_2026.csv` — Capital expenditure dataset.
- `Final_Dataset.csv` — GDP dataset.
- `requirements.txt` — Required Python libraries.

## 3. Environment Setup

The computational analysis was developed using Google Colab. The environment uses Python 3.13.18 and the following package versions:

| Package | Version |
|---|---|
| pandas | 2.2.3 |
| numpy | 2.4.6 |
| matplotlib | 3.10.0 |
| seaborn | 0.13.2 |
| scikit-learn | 1.6.1 |
| scipy | 1.16.3 |

To install the required dependencies, run:

```bash
pip install -r requirements.txt
```

If using Google Colab, run:

```python
!pip install -r requirements.txt
```

Ensure that both CSV datasets are available in the current working directory before executing the notebook.

The notebook should be executed sequentially from top to bottom. Markdown annotations are included throughout the notebook to explain each step of the methodology and the corresponding results.
## 4. Execution Instructions

Open `GDP_Nash_Equilibrium(7).ipynb` and execute all cells sequentially from top to bottom.

The notebook contains the complete code organized step by step, together with Markdown annotations explaining the methodology, procedures, and interpretation of results.

The cells should be executed in their original order, as subsequent sections depend on variables and results generated in previous sections.

## 5. Reproducibility

The notebook is intended to reproduce the computational analysis presented in the accompanying ma
