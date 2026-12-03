# Predicting Loan Defaults with Machine Learning

derelle FIN 410 Project 2 — Individual project. Team member: [Replace with your full name before submission].

## Problem and data
Predict next-month credit card default, rather than actual loan origination outcomes. The UCI Default of Credit Card Clients dataset contains 30,000 Taiwanese customers and 23 explanatory variables. Source: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients (CC BY 4.0; I-Cheng Yeh, 2009). The included CSV is converted from the original UCI XLS, retaining its two header rows and all records. License: https://creativecommons.org/licenses/by/4.0/.

## Method
Remove ID, sex, age and marital status; combine undocumented education categories into other. Scale numeric inputs and one-hot encode education inside each training fold. Stratified 80/20 split (24,000 training, 6,000 test); seed 42. Compare majority baseline, logistic regression and random forest. Select decision thresholds by maximizing F1 on three-fold out-of-fold training predictions, never on test data.

## Results (held-out test)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Majority | .7788 | .0000 | .0000 | .0000 | .5000 |
| Logistic regression | .7903 | .5292 | .4710 | .4984 | .7071 |
| Random forest | .7898 | .5229 | .5667 | .5439 | .7743 |

Random forest detects 752 of 1,327 defaults, missing 575 and falsely flagging 686 non-defaults. Results are historical, not a deployment recommendation. See `results/` for exact metrics and figures.

## Reproduce from a fresh clone
Python 3.13.5 was used. From a terminal:
```sh
git clone https://github.com/dka3-cpu/-FIN410-Project2-Loan-Default.git
cd -- -FIN410-Project2-Loan-Default
python -m venv .venv
```
Activate with `source .venv/bin/activate` (macOS/Linux) or `.venv\Scripts\activate` (Windows Command Prompt), then:
```sh
python -m pip install -r requirements.txt
python run_all.py
```
No API keys or external data downloads are required. Outputs overwrite the saved CSV and PNG files. Compare metrics to six decimal places (minor platform differences may occur). See `report.md` and `ai_log/` for reflection prompts and assistance history.
