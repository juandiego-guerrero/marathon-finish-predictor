# Boston Marathon Finish Time Predictor

**Dashboard:** https://marathon-finish-predictor.streamlit.app/
**Video (3 min):** https://youtu.be/dwJP0199Y9k
**Notebook:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/juandiego-guerrero/marathon-finish-predictor/blob/main/milestone3_modeling.ipynb)

## Question
At the halfway mark, how accurately can we predict a runner's Boston Marathon finish time from their half split, age and gender, and is that accurate enough for race operations to show spectators a projected finish?

This is a **prediction** project, not a causal one. Feature importance shows what helps forecast the finish, not what would change it.

## Data
Boston Marathon finishers 2015–2017 (79,567 runners after cleaning), from Kaggle: https://www.kaggle.com/rojour/boston-results
The cleaned file is `data/boston_clean.csv` (built in `milestone2_eda_final.ipynb`). Runners who did not finish are not in the data.

## Results (held-out test set, 15,914 runners)

| Model | Test MAE (min) | Test RMSE (min) |
|---|---|---|
| **Linear regression (deployed)** | **8.48** (95% CI 8.34–8.60) | 12.07 (11.73–12.43) |
| Gradient boosting | 8.38 (8.24–8.52) | 12.02 (11.65–12.40) |
| Naive rule (half × 2.106) | 8.86 (8.70–9.00) | 13.10 (12.72–13.47) |

- The model was chosen by 5-fold cross-validated RMSE on the training set. The two models are within noise of each other.
- **Uncertainty:** the dashboard shows a 95% range that widens for slower half splits, built from out-of-fold errors. It contained **95.1%** of actual test-set finishes.
- Errors grow with the half split, from about 7 min (sub-1:30) to about 12 min (2:20+).

## Limitations
- MAE of 8.5 min misses the 5-minute target for publishing a point estimate, so the dashboard leads with the range.
- **New race day:** trained on 2015–16 and tested on 2017, the MAE rises to 9.8 min with a +6 min average bias. The model can't see weather.

## Reproduce
```bash
git clone https://github.com/juandiego-guerrero/marathon-finish-predictor
cd marathon-finish-predictor
pip install -r requirements.txt
streamlit run app.py
```
To retrain, run `milestone3_modeling.ipynb` top to bottom (or open it in Colab). It reads `data/boston_clean.csv` and writes `model.pkl` and `metrics.json`.

## Files
- `milestone2_eda_final.ipynb`: EDA and cleaning
- `milestone3_modeling.ipynb`: models, cross-validation, test metrics, interval
- `app.py`: Streamlit dashboard
- `model.pkl`, `metrics.json`: deployed model and its interval
- `data/boston_clean.csv`: cleaned data

## Q&A
Peer questions and answers are in the [Issues tab](../../issues).

*ECON 3916, Northeastern University, Fall 2026 · Juan Diego Guerrero*
