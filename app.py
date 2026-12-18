import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import streamlit as st

st.set_page_config(page_title="Marathon Finish Predictor", layout="wide")


def fmt(minutes):
    """Turn minutes into h:mm, e.g. 205 -> 3:25."""
    h, m = divmod(int(round(minutes)), 60)
    return f"{h}:{m:02d}"


@st.cache_resource
def load_model():
    return joblib.load("model.pkl")


@st.cache_data
def load_metrics():
    with open("metrics.json") as f:
        return json.load(f)


model = load_model()
M = load_metrics()
FEATURES = M["features"]
EDGES = np.array(M["interval_edges"])
Q_LO, Q_HI = np.array(M["q_lo"]), np.array(M["q_hi"])


def make_X(half_min, age, male, year):
    half_min = np.atleast_1d(half_min).astype(float)
    n = len(half_min)
    df = pd.DataFrame({"half_min": half_min, "age": [age] * n,
                       "male": [male] * n, "year": [year] * n})
    return df[FEATURES]


def interval(half_min, pred):
    """95% range from out-of-fold residuals for runners with a similar half split."""
    b = np.digitize(np.atleast_1d(half_min), EDGES[1:-1])
    return pred + Q_LO[b], pred + Q_HI[b]


# --- Header ------------------------------------------------------------
st.title("Marathon finish predictor")
st.markdown(
    "Projected Boston Marathon finish time from a runner's age, gender and "
    "half-marathon split, trained on about 80,000 finishers from 2015–2017."
)

# --- Inputs ------------------------------------------------------------
st.sidebar.header("Runner")
age = st.sidebar.slider("Age", 18, 80, 30)
gender = st.sidebar.radio("Gender", ["Male", "Female"], horizontal=True)
half = st.sidebar.slider("Half-marathon split (minutes)", 65, 180, 100)
st.sidebar.caption(f"That is {fmt(half)} at halfway.")
year = st.sidebar.selectbox("Race conditions like", [2015, 2016, 2017], index=2)
male = 1 if gender == "Male" else 0

# --- Prediction with an interval ----------------------------------------
pred = float(model.predict(make_X([half], age, male, year))[0])
lo, hi = (float(v[0]) for v in interval([half], np.array([pred])))
second_half = pred - half

c1, c2, c3 = st.columns(3)
c1.metric("95% range", f"{fmt(lo)} to {fmt(hi)}")
c2.metric("Projected finish (approx.)", fmt(pred))
c3.metric("Projected second half", fmt(second_half),
          delta=f"{second_half - half:+.0f} min vs first half", delta_color="inverse")

st.caption(
    f"The range comes from the model's errors on runners it had not seen, for runners with a "
    f"similar half split. On held-out runners it contained {M['test_coverage']:.0%} of actual "
    f"finishes. Typical error (test MAE) is {M['test_mae']:.1f} minutes. The range is wider above "
    "than below because runners are more likely to fade badly than to speed up. It does not cover "
    "race-day conditions unlike 2015–2017, or runners who did not finish."
)

# --- Chart that moves with the inputs ------------------------------------
grid = np.linspace(65, 180, 116)
preds = model.predict(make_X(grid, age, male, year))
g_lo, g_hi = interval(grid, preds)

hmm = FuncFormatter(lambda x, _: fmt(x))
fig, ax = plt.subplots(figsize=(8, 4))
ax.fill_between(grid, g_lo, g_hi, alpha=0.2, step="mid", label="95% range")
ax.plot(grid, preds, label="Projected finish")
ax.axvline(half, ls="--", color="red", lw=1)
ax.scatter([half], [pred], color="red", zorder=3, label="This runner")
ax.xaxis.set_major_formatter(hmm)
ax.yaxis.set_major_formatter(hmm)
ax.set_xlabel("Half-marathon split (h:mm)")
ax.set_ylabel("Projected finish (h:mm)")
ax.set_title(f"{gender}, age {age}, {year} conditions")
ax.legend(loc="upper left")
st.pyplot(fig)

st.caption(
    f"Model: {M['model'].lower()}. This is a prediction, not a causal claim: it shows what "
    "finish times typically follow a given half split, not what changing age or gender would do."
)
