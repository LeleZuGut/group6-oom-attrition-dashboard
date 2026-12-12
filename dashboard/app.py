"""
Passau MedCo: employee attrition proof of concept (PoC)
AIBIS Exercise 2, Group 6 "Out of Memory (OOM)", XAI framework: SHAP

Start from this folder with:   streamlit run app.py
"""
import inspect
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st
from sklearn.metrics import confusion_matrix

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # find pipeline.py wherever the app is started from

from pipeline import RF_PARAMS, describe, friendly, load_raw, run_pipeline  # noqa: E402
DATA_CANDIDATES = [HERE.parent / "data" / "emp_attrition.csv",
                   HERE.parent / "data" / "WA_Fn-UseC_-HR-Employee-Attrition.csv",
                   HERE / "emp_attrition.csv"]
DATA_URL = "https://raw.githubusercontent.com/IBM/employee-attrition-aif360/master/data/emp_attrition.csv"

# Colours: orange = raises the risk / left the company, blue = lowers the risk, grey = neutral
UP, DOWN, INK, MUTED, NEUTRAL, GRID, AXIS = "#eb6834", "#2a78d6", "#0b0b0b", "#52514e", "#8a8884", "#ecebe7", "#c9c7c1"

st.set_page_config(page_title="Passau MedCo | Attrition early warning", layout="wide")
# Readable on a projector: limited page width, larger key figures
st.markdown("""<style>
[data-testid="stMainBlockContainer"], .block-container {max-width: 1320px; padding-top: 2.2rem;}
[data-testid="stMetricValue"] {font-size: 2.2rem;}
</style>""", unsafe_allow_html=True)


# ---------------------------------------------------------------- data and model (computed once)
def data_path():
    return next((str(p) for p in DATA_CANDIDATES if p.exists()), DATA_URL)


@st.cache_resource(show_spinner="Training the model and computing SHAP values. This takes a few seconds, once.")
def get_result():
    return run_pipeline(data_path())


@st.cache_data
def get_raw():
    return load_raw(data_path())


res = get_result()
df = res.df
avg = df["Attrition"].mean()
SHAP_PTS = pd.DataFrame(res.shap_values * 100, index=res.X_test.index, columns=res.features)  # percentage points
IMPORTANCE = res.global_importance * 100
RANK = IMPORTANCE.rank(ascending=False).astype(int)

# Can HR act on a characteristic? Yes = direct lever, Indirectly = a phase or situation HR can support,
# No = given characteristic of the person or the role
HR_LEVER = {
    "OverTime": "Yes", "MonthlyIncome": "Yes", "StockOptionLevel": "Yes", "JobLevel": "Yes",
    "BusinessTravel": "Yes", "WorkLifeBalance": "Yes", "JobSatisfaction": "Yes", "EnvironmentSatisfaction": "Yes",
    "TrainingTimesLastYear": "Yes", "YearsSinceLastPromotion": "Yes", "PercentSalaryHike": "Yes",
    "YearsAtCompany": "Indirectly", "YearsWithCurrManager": "Indirectly", "YearsInCurrentRole": "Indirectly",
    "RelationshipSatisfaction": "Indirectly", "JobInvolvement": "Indirectly",
}


def hr_lever(feature):
    return HR_LEVER.get(feature, "No")


# ---------------------------------------------------------------- helpers
def style(fig, height):
    fig.update_layout(height=height, margin=dict(l=10, r=30, t=70, b=10), plot_bgcolor="white",
                      paper_bgcolor="white", font=dict(color=INK, size=15), showlegend=False,
                      hoverlabel=dict(bgcolor="white", font_color=INK, font_size=14))
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=AXIS, tickfont=dict(color=MUTED, size=14),
                     title_font=dict(size=14, color=MUTED))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=AXIS, tickfont=dict(color=INK, size=15))
    return fig


def chart_title(text):
    return dict(text=f"<b>{text}</b>", font=dict(size=18, color=INK), x=0, xanchor="left")


# Newer Streamlit versions size charts with width="stretch", older ones with use_container_width=True
_NEW_WIDTH_API = "width" in inspect.signature(st.plotly_chart).parameters


def show(fig):
    if _NEW_WIDTH_API:
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    else:
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def kpi(col, label, value, note=None):
    col.metric(label, value)
    if note:
        col.caption(note)


def ordinal(n):
    return f"{n}{'th' if 11 <= n % 100 <= 13 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def join_words(items):
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


SAT = {1: "1 Low", 2: "2 Medium", 3: "3 High", 4: "4 Very high"}
WLB = {1: "1 Bad", 2: "2 Good", 3: "3 Better", 4: "4 Best"}


def income_groups(d):
    q1, q2, q3 = d["MonthlyIncome"].quantile([0.25, 0.5, 0.75]).round()
    labels = [f"Q1: up to {q1:,.0f}", f"Q2: {q1:,.0f} to {q2:,.0f}", f"Q3: {q2:,.0f} to {q3:,.0f}", f"Q4: above {q3:,.0f}"]
    return pd.cut(d["MonthlyIncome"], [-np.inf, q1, q2, q3, np.inf], labels=labels).astype(str), labels


# name -> function returning (group label per employee, fixed order or None = sort by rate)
GROUPINGS = {
    "Overtime": lambda d: (d["OverTime"], ["No", "Yes"]),
    "Job role": lambda d: (d["JobRole"], None),
    "Job level (1 = entry)": lambda d: ("Level " + d["JobLevel"].astype(str), [f"Level {i}" for i in range(1, 6)]),
    "Stock option level (0 = none)": lambda d: ("Level " + d["StockOptionLevel"].astype(str), [f"Level {i}" for i in range(4)]),
    "Age group": lambda d: (pd.cut(d["Age"], [17, 24, 29, 39, 49, 60], labels=["18-24", "25-29", "30-39", "40-49", "50-60"]).astype(str),
                            ["18-24", "25-29", "30-39", "40-49", "50-60"]),
    "Years at company": lambda d: (pd.cut(d["YearsAtCompany"], [-1, 2, 5, 10, 60], labels=["0-2", "3-5", "6-10", "11+"]).astype(str),
                                   ["0-2", "3-5", "6-10", "11+"]),
    "Monthly income (quartiles)": income_groups,
    "Business travel": lambda d: (d["BusinessTravel"].map({"Non-Travel": "Never", "Travel_Rarely": "Rarely",
                                                           "Travel_Frequently": "Frequently"}), ["Never", "Rarely", "Frequently"]),
    "Marital status": lambda d: (d["MaritalStatus"], ["Married", "Divorced", "Single"]),
    "Department": lambda d: (d["Department"], None),
    "Job satisfaction": lambda d: (d["JobSatisfaction"].map(SAT), list(SAT.values())),
    "Environment satisfaction": lambda d: (d["EnvironmentSatisfaction"].map(SAT), list(SAT.values())),
    "Work-life balance": lambda d: (d["WorkLifeBalance"].map(WLB), list(WLB.values())),
    "Education field": lambda d: (d["EducationField"], None),
    "Gender": lambda d: (d["Gender"], ["Female", "Male"]),
}


def rate_table(groups, order):
    t = df.groupby(groups.rename("group"))["Attrition"].agg(rate="mean", employees="size", left="sum")
    return t.loc[order] if order else t.sort_values("rate", ascending=False)


def bar_chart(labels, rates, employees, title, others=None):
    hover = "<b>%{y}</b><br>Attrition rate: %{x:.1f}%<br>%{customdata[0]} employees"
    custom = np.c_[employees] if others is None else np.c_[employees, np.asarray(others) * 100]
    if others is not None:
        hover += "<br>Everyone else: %{customdata[1]:.0f}%"
    fig = go.Figure(go.Bar(
        x=np.asarray(rates) * 100, y=labels, orientation="h", marker_color=UP, customdata=custom,
        text=[f"{r:.0%}" for r in rates], textposition="outside", cliponaxis=False, hovertemplate=hover + "<extra></extra>"))
    fig.add_vline(x=avg * 100, line_dash="dash", line_color=INK, line_width=1,
                  annotation_text=f"Company average {avg:.0%}", annotation_position="top")
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="Share of employees who left (%)", range=[0, max(max(rates), avg) * 100 * 1.2])
    fig.update_layout(title=chart_title(title))
    return style(fig, max(300, 150 + 50 * len(labels)))


def compare(label, mask, other_label=""):
    a, b = df.loc[mask, "Attrition"].mean(), df.loc[~mask, "Attrition"].mean()
    return {"label": label, "a": a, "b": b, "other": other_label, "factor": a / b, "n": int(mask.sum())}


# Plain-language direction of a feature in the model, computed from the SHAP values of the test employees
LOW_HIGH = {
    "Age": ("younger employees", "older employees"),
    "MonthlyIncome": ("lower income", "higher income"),
    "YearsWithCurrManager": ("short time with the current manager", "long time with the current manager"),
    "TotalWorkingYears": ("little work experience", "long work experience"),
    "YearsAtCompany": ("first years at the company", "many years at the company"),
    "YearsInCurrentRole": ("short time in the current role", "long time in the current role"),
    "NumCompaniesWorked": ("few previous employers", "many previous employers"),
    "DistanceFromHome": ("short distance from home", "long distance from home"),
}
LEVEL_WORDS = {("StockOptionLevel", 0): "no stock options", ("JobLevel", 1): "entry level (job level 1)"}


def highest_risk_for(feature):
    values, pushes = res.X_test[feature], SHAP_PTS[feature]
    if values.dtype.kind in "biuf" and values.nunique() > 5:          # continuous: direction of the relation
        corr = values.corr(pushes, method="spearman")
        if abs(corr) < 0.3:
            return "no clear direction"
        low, high = LOW_HIGH.get(feature, (f"low {friendly(feature).lower()}", f"high {friendly(feature).lower()}"))
        return low if corr < 0 else high
    top = pushes.groupby(values).mean().idxmax()                     # categories: group with the highest push
    if feature == "OverTime":
        return "employees with overtime" if top == "Yes" else "employees without overtime"
    return LEVEL_WORDS.get((feature, top), str(top))


def lowercase_first(text):
    return text[:1].lower() + text[1:]


# ================================================================ header
st.title("Why do employees leave Passau MedCo?")
st.caption("Prototype of an attrition early-warning tool with SHAP explanations | Random forest | "
           'Synthetic IBM HR data, 1,470 employees | AIBIS Exercise 2, Group 6 "Out of Memory (OOM)"')

tab0, tab1, tab2, tab3 = st.tabs(["Overview", "Who leaves?", "Early warning", "Why?"])

n_test, n_left = len(res.y_test), int(res.y_test.sum())
tn0, fp0, fn0, tp0 = confusion_matrix(res.y_test, res.proba_test >= res.threshold).ravel()

# ================================================================ tab 0: overview for management
with tab0:
    ot_yes = df.loc[df["OverTime"] == "Yes", "Attrition"].mean()
    ot_no = df.loc[df["OverTime"] == "No", "Attrition"].mean()
    top_feature, second_feature = IMPORTANCE.index[0], IMPORTANCE.index[1]
    with_ot = res.X_test["OverTime"] == "Yes"
    ot_entry = SHAP_PTS.loc[with_ot & (res.X_test["JobLevel"] == 1), "OverTime"].mean()
    ot_higher = SHAP_PTS.loc[with_ot & (res.X_test["JobLevel"] >= 2), "OverTime"].mean()
    first_years = compare("", df["YearsAtCompany"] <= 2)
    combo = compare("", (df["Age"] < 30) & (df["OverTime"] == "Yes") & (df["JobLevel"] == 1))

    c = st.columns(4)
    kpi(c[0], "Attrition rate", f"{avg:.1%}", f"{int(df['Attrition'].sum())} of {len(df):,} employees left")
    kpi(c[1], "Strongest driver", friendly(top_feature),
        f"{IMPORTANCE[top_feature] / IMPORTANCE[second_feature]:.1f} times as strong as the next characteristic")
    kpi(c[2], "Leavers caught early", f"{tp0} of {tp0 + fn0}", "by the early warning, among employees it has never seen")
    kpi(c[3], "Alerts that are right", f"{tp0 / (tp0 + fp0):.0%}", f"{tp0} of {tp0 + fp0} alerts")

    st.markdown("#### What drives attrition")
    c = st.columns(3)
    with c[0].container(border=True):
        st.metric("Overtime", f"{ot_yes:.0%} vs. {ot_no:.0%}")
        st.markdown("left the company with vs. without overtime. The model weighs overtime more than anything else.")
    with c[1].container(border=True):
        st.metric("First two years", f"{first_years['a']:.0%} vs. {first_years['b']:.0%}")
        st.markdown("left in their first two years vs. later. Entry level, low pay and no stock options also raise the risk.")
    with c[2].container(border=True):
        st.metric("Young, overtime, entry level", f"{combo['a']:.0%}")
        st.markdown(f"of the {combo['n']} employees under 30 with overtime at job level 1 left. In the model, overtime "
                    f"adds {ot_entry:.0f} points to their risk, {ot_higher:.0f} at higher levels.")

    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("#### What HR can do")
        jl1 = df["JobLevel"] == 1
        ot_jl1 = df.loc[jl1 & (df["OverTime"] == "Yes"), "Attrition"].mean()
        so0_jl1 = df.loc[jl1 & (df["StockOptionLevel"] == 0), "Attrition"].mean()
        so1_jl1 = df.loc[jl1 & (df["StockOptionLevel"] == 1), "Attrition"].mean()
        by_role = df.groupby("JobRole")["Attrition"].agg(["mean", "sum"])
        st.markdown(
            f"1. **Reduce overtime**, starting with entry-level teams: {ot_jl1:.0%} of employees with overtime at "
            f"job level 1 left; for them, overtime is the largest single push in the model (+{ot_entry:.0f} points).\n"
            f"2. **Make entry roles worth staying in:** pay and stock options for job level 1 "
            f"({so0_jl1:.0%} leave without stock options vs. {so1_jl1:.0%} with).\n"
            f"3. **Strengthen the first two years:** onboarding, mentoring, regular talks with the manager "
            f"and a visible path out of job level 1 ({first_years['a']:.0%} leave within their first two years).\n"
            f"4. **Use the early warning for team-level measures**, with human review. Pilot with Sales Representatives "
            f"(highest rate, {by_role.loc['Sales Representative', 'mean']:.0%}) and Laboratory Technicians "
            f"(most leavers, {int(by_role.loc['Laboratory Technician', 'sum'])}).\n\n"
            "HR can act on overtime, pay and stock options; age, marital status and work experience only show who is affected.")
    with right:
        st.markdown("#### What the early warning can and cannot do")
        st.markdown(
            f"- **Can:** catch {tp0} of {tp0 + fn0} leavers among employees it has never seen, and show why.\n"
            f"- **Cannot:** decide about individuals. {fp0} of {tp0 + fp0} alerts concern employees who stayed.\n"
            "- **Shows associations**, not proven causes, learned from synthetic data.\n"
            f"- **Fairness:** age ranks {ordinal(RANK['Age'])} and is protected under the AGG; gender is hardly used.")
    st.caption("The recommendations follow from patterns in the data and the model; their effect should be tested, "
               "for example in a pilot team.")

# ================================================================ tab 1: who leaves (EDA)
with tab1:
    groups = [
        compare("Under 30, overtime, job level 1", (df["Age"] < 30) & (df["OverTime"] == "Yes") & (df["JobLevel"] == 1)),
        compare("Sales Representatives", df["JobRole"] == "Sales Representative"),
        compare("Overtime", df["OverTime"] == "Yes"),
        compare("First two years at the company", df["YearsAtCompany"] <= 2),
        compare("Job level 1 (entry level)", df["JobLevel"] == 1),
        compare("Frequent business travel", df["BusinessTravel"] == "Travel_Frequently"),
        compare("No stock options", df["StockOptionLevel"] == 0),
    ]
    groups = sorted(groups, key=lambda g: -g["a"])
    left, right = st.columns([3, 2], gap="large")
    with left:
        show(bar_chart([g["label"] for g in groups], [g["a"] for g in groups], [g["n"] for g in groups],
                       "Where Passau MedCo loses the most people", others=[g["b"] for g in groups]))
    with right:
        st.markdown("#### In short")
        st.markdown(
            f"- On average, **{avg:.0%}** of employees left.\n"
            f"- **{groups[0]['label']}:** {groups[0]['a']:.0%}, the most critical group ({groups[0]['n']} employees).\n"
            "- Overtime and the early career stand out; the risk groups overlap.")
        st.caption("Associations in historical data, not proven causes. Hover over a bar for group size and comparison.")

    with st.expander("Compare by any other characteristic"):
        choice = st.selectbox("Characteristic", list(GROUPINGS), index=0)
        grouping, order = GROUPINGS[choice](df)
        t = rate_table(grouping, order)
        high = t["rate"].idxmax()
        show(bar_chart(list(t.index.astype(str)), list(t["rate"]), list(t["employees"]),
                       f"{choice}: highest attrition for {high} ({t.loc[high, 'rate']:.0%})"))
        if (t["employees"] < 50).any():
            st.caption("Groups with fewer than 50 employees can show extreme rates by chance.")

    with st.expander("Data quality and preparation"):
        raw = get_raw()
        constant = [col for col in raw.columns if raw[col].nunique() == 1]
        st.markdown(
            f"- {raw.shape[0]:,} rows and {raw.shape[1]} columns: 1 target (Attrition) and {raw.shape[1] - 1} features.\n"
            f"- Missing values: {int(raw.isna().sum().sum())}. Duplicate rows: {int(raw.duplicated().sum())}.\n"
            f"- Removed without information: {', '.join(constant)} (same value for everyone) and EmployeeNumber (only an ID).\n"
            f"- The dataset is synthetic, created by IBM data scientists. Findings describe a fictional company.")

# ================================================================ tab 2: early warning (model)
with tab2:
    st.markdown(
        f"A **random forest** ({RF_PARAMS['n_estimators']} decision trees) gives every employee a **risk score**. "
        f"It learned from 80% of the employees and is tested here on the other 20% it has never seen "
        f"({n_test} employees, {n_left} of whom left). **HR decides from which score it takes a closer look.**")

    threshold = st.slider(
        "Alert from a risk score of",
        min_value=0.05, max_value=0.60, value=float(res.threshold), step=0.01, key="threshold",
        help="Lower = more leavers caught, but more false alarms. Higher = fewer false alarms, but more leavers missed.")
    pred = res.proba_test >= threshold
    tn, fp, fn, tp = confusion_matrix(res.y_test, pred).ravel()

    c = st.columns(3)
    kpi(c[0], "Leavers caught", f"{tp} of {tp + fn}", f"{tp / (tp + fn):.0%} of all leavers")
    kpi(c[1], "Alerts that are right", f"{tp / (tp + fp):.0%}" if tp + fp else "no alerts", f"{tp} of {tp + fp} alerts")
    kpi(c[2], "False alarms", f"{fp}", f"of {tn + fp} employees who stayed")

    left, right = st.columns([3, 2], gap="large")
    with left:
        cm = np.array([[tn, fp], [fn, tp]])
        words = np.array([["stayed, no alert", "false alarm"], ["missed leaver", "leaver caught"]])
        fig = go.Figure(go.Heatmap(
            z=cm, x=["No alert", "Alert"], y=["Actually stayed", "Actually left"],
            text=[[f"<b>{cm[i, j]}</b><br>{words[i, j]}" for j in range(2)] for i in range(2)],
            texttemplate="%{text}", textfont=dict(size=17), colorscale="Blues", showscale=False,
            zmin=0, zmax=cm.max() * 1.15, hovertemplate="%{y}, %{x}: %{z}<extra></extra>", xgap=3, ygap=3))
        fig.update_yaxes(autorange="reversed")
        fig.update_layout(title=chart_title(f"{tp + fp} alerts: {tp} leavers caught, {fp} false alarms, {fn} leavers missed"))
        show(style(fig, 380))
    with right:
        tp50 = int(((res.proba_test >= 0.5) & (res.y_test.values == 1)).sum())
        st.markdown("#### The trade-off")
        st.markdown(
            f"- **Our setting {res.threshold:.2f}** catches {tp0} of {n_left} leavers.\n"
            f"- **The standard setting 0.50** would catch only {tp50} of {n_left}: only {avg:.0%} of employees leave, "
            "so few reach a score of 50%.\n"
            "- **Every alert means a conversation, not a decision.**")
        if abs(threshold - res.threshold) > 1e-9:
            st.info(f"You moved the slider away from our setting of {res.threshold:.2f}.")

    with st.expander("Can we rely on it?"):
        st.markdown(
            "- **Useful as an early warning:** it ranks employees by risk far better than chance.\n"
            "- **Not precise enough for decisions about individuals:** many alerted employees stay. A human must decide.\n"
            "- **A score, not an exact probability:** 86% means \"very high risk\", not an exact chance of leaving.\n"
            "- **Synthetic data:** results describe a fictional company and need confirmation with real data.")

    with st.expander("Technical details: model settings and evaluation"):
        depth = "no limit" if RF_PARAMS["max_depth"] is None else str(RF_PARAMS["max_depth"])
        st.dataframe(pd.DataFrame([
            ["Number of trees", str(RF_PARAMS["n_estimators"]), "Enough trees for stable predictions; kept fixed while the other settings were tested."],
            ["Maximum depth", depth, "Tested from depth 3 to unlimited: a depth limit did not improve predictions for new employees."],
            ["Minimum employees per leaf", str(RF_PARAMS["min_samples_leaf"]), "Prevents rules that describe only one or two employees; confirmed by the grid search."],
            ["Class weights", "none", "Balanced class weights were tested in the grid search and did not work better."],
            ["Features per split", "square root of all", "Makes the trees different from each other (standard setting)."],
            ["Train-test split", "80 / 20, stratified", "Both parts contain the same share of leavers (16%)."],
            ["Decision threshold", f"{res.threshold:.2f}", "Best F1 on the validation data (5-fold cross-validation): missed leavers and false alarms weighted equally."],
        ], columns=["Setting", "Value", "Why"]), hide_index=True, width="stretch")
        st.markdown(
            f"- **ROC-AUC on the test set: {res.test_auc:.2f}** (1.0 = perfect ranking, 0.5 = random), independent of "
            "the threshold.\n"
            f"- **Recall {tp / (tp + fn):.2f}, precision {(tp / (tp + fp) if tp + fp else 0):.2f}** at the threshold currently set.\n"
            f"- **Training vs. new data:** on the training data the ROC-AUC is {res.train_auc:.2f}. This gap is typical for a "
            "random forest; simpler forests did not perform better on new employees.\n"
            "- A forest with scikit-learn's default settings ranks employees just as well. The decisive lever is the "
            "decision threshold, not the hyperparameters.")

# ================================================================ tab 3: SHAP
with tab3:
    st.markdown(
        f"**SHAP** splits every risk score fairly among the characteristics, like a team bonus among team members. "
        f"It starts from the **average risk of {res.base_value:.0%}**; each characteristic pushes the risk **up** (orange) "
        "or **down** (blue).")

    info = res.test_info
    letters = {"Clear leaver": "A", "Clear stayer": "B", "Borderline case": "C"}
    options = {f"Example {letters[name]}: {name.lower()}": idx for name, idx in res.cases.items()}
    other_label = "Another test employee"
    pick = st.radio("Example", list(options) + [other_label], horizontal=True)
    if pick == other_label:
        ranked = info.sort_values("predicted_risk", ascending=False)
        # plain text options (unique per employee) work the same in every Streamlit version
        employee_options = {f"ID {r.EmployeeNumber} | risk {r.predicted_risk:.1%} | "
                            f"actually {'left' if r.actual_left else 'stayed'}": k for k, r in ranked.iterrows()}
        idx = employee_options[st.selectbox("Test employee (sorted by risk)", list(employee_options))]
    else:
        idx = options[pick]

    i = res.X_test.index.get_loc(idx)
    feats = res.features   # 30 original features, in the column order of the SHAP values
    risk, sv, x = float(res.proba_test[i]), res.shap_values[i], res.X_test.loc[idx, feats]
    actual = bool(info.loc[idx, "actual_left"])

    c = st.columns(3)
    c[0].metric("Risk score", f"{risk:.1%}", f"{(risk - res.base_value) * 100:+.0f} points vs. average",
                delta_color="inverse")
    note = f"alert from {threshold:.2f} (set in Early warning)"
    if abs(risk - threshold) < 0.01:
        note += f"; close call: {risk:.1%} is just {'above' if risk >= threshold else 'below'}"
    kpi(c[1], "Early warning", "Alert" if risk >= threshold else "No alert", note)
    kpi(c[2], "What really happened", "Left the company" if actual else "Stayed")

    # explanation in plain words: the three strongest pushes in the main direction, and which of them HR can act on
    order = np.argsort(-np.abs(sv))
    raises = risk >= res.base_value
    main = [j for j in order if (sv[j] > 0) == raises][:3]
    named = [f"**{lowercase_first(describe(feats[j], x.iloc[j]))}** ({sv[j] * 100:+.1f})" for j in main]
    levers = [lowercase_first(friendly(feats[j])) for j in main if hr_lever(feats[j]) == "Yes"]
    lever_text = (f"Of these, HR can directly influence {join_words(levers)}." if levers
                  else "None of these can be influenced directly by HR.")
    with st.container(border=True):
        st.markdown(f"**Why {risk:.1%}?** {'Raised' if raises else 'Lowered'} mainly by {join_words(named)} points. "
                    f"{lever_text}")

    left, right = st.columns([3, 2], gap="large")
    with left:
        n_show = 7
        top, rest = order[:n_show], order[n_show:]
        labels = (["Average risk (start)"] + [describe(feats[j], x.iloc[j]) for j in top]
                  + [f"{len(rest)} other characteristics", "Risk score"])
        values = [res.base_value * 100] + [sv[j] * 100 for j in top] + [sv[rest].sum() * 100, risk * 100]
        text = [f"{res.base_value:.1%}"] + [f"{v:+.1f}" for v in values[1:-1]] + [f"{risk:.1%}"]
        running = res.base_value * 100 + np.cumsum(values[1:-1])
        x_max = max(running.max(), res.base_value * 100, risk * 100, threshold * 100)
        x_range = x_max * 1.2 + 4
        fig = go.Figure(go.Waterfall(
            orientation="h", y=labels, x=values, measure=["absolute"] + ["relative"] * (n_show + 1) + ["total"],
            text=text, cliponaxis=False,
            # large bars carry their value inside, small ones outside (keeps labels clear of the axis)
            textposition=["inside"] + ["inside" if abs(v) >= 0.12 * x_range else "outside" for v in values[1:-1]] + ["outside"],
            insidetextfont=dict(color="white"), textangle=0,
            increasing=dict(marker=dict(color=UP)), decreasing=dict(marker=dict(color=DOWN)),
            totals=dict(marker=dict(color=NEUTRAL)), connector=dict(line=dict(color=AXIS, width=1)),
            hovertemplate="%{y}<br>%{text}<extra></extra>"))
        fig.add_vline(x=threshold * 100, line_dash="dot", line_color=MUTED, line_width=1,
                      annotation_text=f"alert from {threshold:.0%}", annotation_position="top")
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(title="Risk score (%); bars in percentage points", range=[0, x_range])
        fig.update_layout(title=chart_title("How the risk score builds up"))
        show(style(fig, 520))
    with right:
        row = df.loc[idx]
        # job-related context only (data minimisation); age is shown because it is part of the explanation
        profile = pd.DataFrame({"Characteristic": [
            "Age", "Department", "Job role", "Job level", "Monthly income", "Overtime",
            "Years at company", "Stock option level", "Job satisfaction"],
            "Value": [row["Age"], row["Department"], row["JobRole"], f"{row['JobLevel']} of 5",
                      f"{row['MonthlyIncome']:,}", row["OverTime"], row["YearsAtCompany"],
                      f"{row['StockOptionLevel']} of 3", SAT[row["JobSatisfaction"]]]})
        profile["Value"] = profile["Value"].astype(str)
        st.markdown(f"**Job context** (synthetic test employee, ID {info.loc[idx, 'EmployeeNumber']})")
        st.dataframe(profile, hide_index=True, width="stretch")
        st.caption("In practice, individual risk scores would only be visible to authorised HR staff.")

    st.divider()
    st.markdown("### What drives the risk across all employees?")
    g_left, g_right = st.columns([1, 1], gap="large")
    g = IMPORTANCE.head(10)
    with g_left:
        fig = go.Figure(go.Bar(
            x=g.values, y=[friendly(f) for f in g.index], orientation="h",
            marker_color=[UP] + [NEUTRAL] * (len(g) - 1),
            text=[f"{v:.1f}" for v in g.values], textposition="outside", cliponaxis=False,
            hovertemplate="%{y}: moves the risk by %{x:.1f} points on average<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(title="Average push on the risk score (percentage points)", range=[0, g.values.max() * 1.2])
        fig.update_layout(title=chart_title(f"{friendly(g.index[0])} is the strongest driver "
                                            f"({g.iloc[0] / g.iloc[1]:.1f} times the next)"))
        show(style(fig, 500))
    with g_right:
        st.markdown("**Highest risk for ... and can HR act on it?**")
        st.dataframe(pd.DataFrame({
            "Characteristic": [friendly(f) for f in g.index],
            "Highest risk for": [highest_risk_for(f) for f in g.index],
            "HR can act on it": [hr_lever(f) for f in g.index],
        }), hide_index=True, width="stretch")
        st.caption("Directions read from the SHAP values of all test employees. \"Indirectly\" = a phase HR can "
                   "support, e.g. the first years or the relationship with the manager.")

    with st.container(border=True):
        st.markdown(
            f"**Fairness check:** age ranks {ordinal(RANK['Age'])} and is protected under the AGG; marital status "
            f"({ordinal(RANK['MaritalStatus'])}) is personal information; gender is hardly used "
            f"({ordinal(RANK['Gender'])} of {len(RANK)}). Use the early warning for company-wide measures, not for "
            "decisions about individuals. Used for such decisions, it would count as a high-risk AI system under the "
            "EU AI Act, with a right to an explanation for the employees.")

    with st.expander("Technical details: local vs. global ranking and beeswarm plot"):
        local_vs_global = pd.DataFrame([{
            "Local rank": n + 1,
            "Characteristic": describe(feats[j], x.iloc[j]),
            "Push (points)": f"{sv[j] * 100:+.1f}",
            "Global rank": int(RANK[feats[j]]),
        } for n, j in enumerate(order[:5])])
        st.markdown("**Local vs. global for the selected employee**")
        st.dataframe(local_vs_global, hide_index=True, width="stretch")
        st.caption("A high global rank number for a top local characteristic means this employee is driven by something "
                   "that matters little for the model as a whole.")

        @st.cache_resource
        def beeswarm_figure():
            # colour: numeric value; overtime and gender as 0/1; other text features grey (no order)
            colour = res.X_test[res.features].copy()
            colour["OverTime"] = (colour["OverTime"] == "Yes").astype(int)
            colour["Gender"] = (colour["Gender"] == "Male").astype(int)
            for f in colour.columns:
                if colour[f].dtype.kind not in "biuf":
                    colour[f] = np.nan
            expl = shap.Explanation(values=res.shap_values * 100, base_values=np.full(len(res.shap_values), res.base_value * 100),
                                    data=colour.astype(float).values, feature_names=[friendly(f) for f in res.features])
            plt.figure()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)   # grey dots have no colour value
                shap.plots.beeswarm(expl, max_display=11, show=False)
            plt.xlabel("Impact on the risk score (percentage points)")
            fig = plt.gcf()
            fig.set_size_inches(9, 6)
            return fig
        st.markdown("**Beeswarm plot:** one dot per employee. Right of the centre line = pushes the risk up. Red = high "
                    "value of the characteristic, blue = low value, grey = text characteristic with several categories.")
        st.pyplot(beeswarm_figure())

    st.caption("Limits: SHAP explains how the model uses the data, not why people really leave. Related characteristics "
               "(job level, income, working years) share their influence. Synthetic data.")
