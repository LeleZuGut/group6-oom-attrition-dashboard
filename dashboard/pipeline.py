"""
Data preparation, final model and SHAP explanations for the dashboard.

Data preparation, train-test split, model, decision threshold and SHAP grouping are identical to
the notebooks (Part 2: final random forest, Part 3: SHAP), so the dashboard shows the same numbers.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# ---------------------------------------------------------------- settings (as in the notebooks)
RANDOM_STATE = 42
TEST_SIZE = 0.20
CONSTANT_COLS = ["EmployeeCount", "Over18", "StandardHours"]
ID_COL = "EmployeeNumber"
RF_PARAMS = {
    "n_estimators": 300,       # number of trees
    "max_depth": None,         # no depth limit (no tree grows deeper than 18 levels)
    "min_samples_leaf": 3,     # at least 3 employees per leaf
    "random_state": RANDOM_STATE,
}
THRESHOLD = 0.22               # chosen in Part 2: best F1 on the validation data (5-fold cross-validation)

# Readable names for charts and tables
FRIENDLY = {
    "Age": "Age", "BusinessTravel": "Business travel", "DailyRate": "Daily rate", "Department": "Department",
    "DistanceFromHome": "Distance from home", "Education": "Education level", "EducationField": "Education field",
    "EnvironmentSatisfaction": "Environment satisfaction", "Gender": "Gender", "HourlyRate": "Hourly rate",
    "JobInvolvement": "Job involvement", "JobLevel": "Job level", "JobRole": "Job role",
    "JobSatisfaction": "Job satisfaction", "MaritalStatus": "Marital status", "MonthlyIncome": "Monthly income",
    "MonthlyRate": "Monthly rate", "NumCompaniesWorked": "Previous employers", "OverTime": "Overtime",
    "PercentSalaryHike": "Last salary increase (%)", "PerformanceRating": "Performance rating",
    "RelationshipSatisfaction": "Relationship satisfaction", "StockOptionLevel": "Stock option level",
    "TotalWorkingYears": "Total working years", "TrainingTimesLastYear": "Trainings last year",
    "WorkLifeBalance": "Work-life balance", "YearsAtCompany": "Years at company",
    "YearsInCurrentRole": "Years in current role", "YearsSinceLastPromotion": "Years since last promotion",
    "YearsWithCurrManager": "Years with current manager",
}
TRAVEL_WORDS = {"Non-Travel": "never", "Travel_Rarely": "rarely", "Travel_Frequently": "frequently"}
# Upper end of rating scales, so a value reads as "3 of 4"
SCALES = {"EnvironmentSatisfaction": 4, "JobSatisfaction": 4, "RelationshipSatisfaction": 4,
          "WorkLifeBalance": 4, "JobInvolvement": 4, "PerformanceRating": 4,
          "Education": 5, "JobLevel": 5, "StockOptionLevel": 3}


def friendly(feature):
    """Readable name of a feature, e.g. 'JobRole' -> 'Job role'."""
    return FRIENDLY.get(feature, feature)


def describe(feature, value):
    """Feature plus the employee's value in plain language, e.g. 'Overtime: yes'."""
    if feature in ("OverTime", "Gender"):
        return f"{friendly(feature)}: {str(value).lower()}"
    if feature == "BusinessTravel":
        return f"Business travel: {TRAVEL_WORDS.get(value, value)}"
    if isinstance(value, str):
        return f"{friendly(feature)}: {value}"
    if feature in SCALES:
        return f"{friendly(feature)}: {int(value)} of {SCALES[feature]}"
    return f"{friendly(feature)}: {value:,.0f}"


# ---------------------------------------------------------------- data
def load_raw(path):
    return pd.read_csv(path, encoding="utf-8-sig")


def clean(df_raw):
    """Drop columns without information and make the target numeric (1 = left). Keeps the ID for the tables."""
    df = df_raw.drop(columns=CONSTANT_COLS).copy()
    df["Attrition"] = (df["Attrition"] == "Yes").astype(int)
    return df


# ---------------------------------------------------------------- results
@dataclass
class Result:
    df: pd.DataFrame                 # cleaned data incl. EmployeeNumber, for the workforce tab
    X_test: pd.DataFrame             # original features of the test employees
    y_test: pd.Series
    model: Pipeline
    threshold: float                 # decision threshold from Part 2
    proba_test: np.ndarray           # predicted probability of leaving, test set
    train_auc: float
    test_auc: float
    features: list                   # the 30 original features, in the column order of shap_values
    shap_values: np.ndarray          # SHAP values for class "left", test set, summed per original feature
    base_value: float                # average predicted risk (SHAP starting point)
    global_importance: pd.Series     # mean |SHAP| per feature, sorted
    test_info: pd.DataFrame          # EmployeeNumber, actual, predicted risk per test employee
    cases: dict                      # the three example employees (index labels)


def run_pipeline(path):
    df = clean(load_raw(path))
    X, y = df.drop(columns=["Attrition", ID_COL]), df["Attrition"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)

    # Final model: one-hot encoding for the 7 text features, numeric features unchanged
    categorical_columns = X_train.select_dtypes(exclude="number").columns.tolist()
    preprocessor = ColumnTransformer(
        [("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_columns)], remainder="passthrough")
    model = Pipeline([("preprocessing", preprocessor), ("classifier", RandomForestClassifier(**RF_PARAMS))])
    model.fit(X_train, y_train)
    proba_test = model.predict_proba(X_test)[:, 1]

    # SHAP: exact TreeExplainer, class 1 = "left the company"; one-hot columns summed per original feature
    encoder = model["preprocessing"].named_transformers_["categorical"]
    numeric_columns = [c for c in X.columns if c not in categorical_columns]
    column_to_feature = [f for f, cats in zip(categorical_columns, encoder.categories_) for _ in cats] + numeric_columns
    expected_names = ([f"categorical__{f}_{c}" for f, cats in zip(categorical_columns, encoder.categories_) for c in cats]
                      + [f"remainder__{c}" for c in numeric_columns])
    assert list(model["preprocessing"].get_feature_names_out()) == expected_names
    explainer = shap.TreeExplainer(model["classifier"])
    values = explainer.shap_values(model["preprocessing"].transform(X_test))[:, :, 1]
    grouped = pd.DataFrame(values, index=X_test.index, columns=column_to_feature).T.groupby(level=0, sort=False).sum().T
    base_value = float(explainer.expected_value[1])
    global_importance = grouped.abs().mean().sort_values(ascending=False)

    test_info = pd.DataFrame({"EmployeeNumber": df.loc[X_test.index, ID_COL].values,
                              "actual_left": y_test.values, "predicted_risk": proba_test}, index=X_test.index)
    leavers, stayers = test_info[test_info["actual_left"] == 1], test_info[test_info["actual_left"] == 0]
    cases = {
        "Clear leaver": leavers["predicted_risk"].idxmax(),
        "Clear stayer": stayers["predicted_risk"].idxmin(),
        "Borderline case": (test_info["predicted_risk"] - THRESHOLD).abs().idxmin(),
    }

    return Result(
        df=df, X_test=X_test, y_test=y_test, model=model, threshold=THRESHOLD, proba_test=proba_test,
        train_auc=roc_auc_score(y_train, model.predict_proba(X_train)[:, 1]),
        test_auc=roc_auc_score(y_test, proba_test),
        features=list(grouped.columns), shap_values=grouped.values, base_value=base_value,
        global_importance=global_importance, test_info=test_info, cases=cases)
