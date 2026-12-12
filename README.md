# Passau MedCo: Attrition Early-Warning Dashboard

AI-Based Business Information Systems (University of Passau, WS 2026/27), Exercise 2 (Explainable AI) | Group 6 "Out of Memory (OOM)" | XAI framework: SHAP

This repository contains the dashboard from our submission of 8 December 2026. The code (`dashboard/app.py`, `dashboard/pipeline.py`), the data and the package versions are identical to the submitted ZIP. Only the Streamlit configuration file was moved from `dashboard/.streamlit/` to the repository root, because Streamlit Community Cloud reads it there.

## Contents

| File or folder | Content |
| --- | --- |
| `dashboard/app.py` | Dashboard (prototype of an early-warning tool) with four tabs: Overview, Who leaves?, Early warning, Why? |
| `dashboard/pipeline.py` | Data preparation, model and SHAP values for the dashboard |
| `data/emp_attrition.csv` | IBM HR Analytics Employee Attrition & Performance data set: 1,470 employees, 35 columns, synthetic |
| `.streamlit/config.toml` | Theme and toolbar settings |
| `requirements.txt` | Python packages |

## Final model

- Random forest with 300 trees, no depth limit, at least 3 employees per leaf, no class weights, default feature sampling (`sqrt`), `random_state=42`
- Stratified 80/20 split: 1,176 training employees (190 leavers), 294 test employees (47 leavers)
- Hyperparameters and alert threshold chosen with 5-fold cross-validation on the training data only; the test set was used once
- Alert threshold 0.22 (best F1 on the validation data)
- Test results: 30 of 47 leavers found (recall 63.8%), 30 of 72 alerts correct (precision 41.7%), F1 0.504, ROC-AUC 0.805

## Run locally

Python 3.12 or 3.13 (shap 0.54.1 needs at least 3.12). From the repository root:

```
pip install -r requirements.txt
streamlit run dashboard/app.py
```

The browser opens at `http://localhost:8501`. On the first start, the dashboard trains the model, which takes a few seconds.

## Notes

- The data set is synthetic. All results describe this data set, not a real company.
- The model shows associations, not causes. It is meant as an early-warning signal for teams, with a person reviewing every alert, not for decisions about individual employees.

## Data source

Pavansubhash. (2017). *IBM HR Analytics Employee Attrition & Performance* [Data set]. Kaggle. https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset

IBM. (n.d.). *employee-attrition-aif360: Predict employee attrition* [Data set / Code repository]. GitHub. https://github.com/IBM/employee-attrition-aif360
