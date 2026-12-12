# ForgeGuard — Industrial Predictive Maintenance

An end-to-end machine-learning portfolio project that estimates machine-failure risk from operating conditions and sensor readings.

> **Dataset limitation:** UCI AI4I 2020 is synthetic. It is a public benchmark, not proof that this model is safe or accurate on a real factory's equipment. Real deployment requires site-specific data, time-aware validation, calibration, monitoring, and maintenance-engineer review.

## Workflow

~~~text
UCI dataset -> data preparation -> leakage-aware features
            -> train / validation / test split
            -> logistic regression vs random forest
            -> validation threshold selection
            -> held-out test metrics
            -> saved model -> FastAPI -> Streamlit UI
~~~

## Dataset

Uses the [UCI AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i). It contains 10,000 synthetic industrial observations. Target: Machine failure.

Only these prediction-time features are used: Type, Air temperature [K], Process temperature [K], Rotational speed [rpm], Torque [Nm], Tool wear [min]. ID columns and failure-mode columns (TWF, HDF, PWF, OSF, RNF) are excluded to avoid target leakage.

Citation: Matzka, S. (2020). AI4I 2020 Predictive Maintenance Dataset. UCI Machine Learning Repository. https://doi.org/10.24432/C5HS5C. Dataset license: CC BY 4.0.

## Setup (Windows PowerShell)

~~~powershell
git clone https://github.com/haitemcs/mach.git
cd mach
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt

python -m src.data
python -m src.train
uvicorn app.main:app --reload
~~~

API docs: http://127.0.0.1:8000/docs

In another terminal: streamlit run dashboard.py

## Example request

~~~json
{
  "machine_type": "M",
  "air_temperature_k": 300.1,
  "process_temperature_k": 310.0,
  "rotational_speed_rpm": 1500,
  "torque_nm": 40.0,
  "tool_wear_min": 120
}
~~~

Send it as POST /predict. The API returns failure probability, selected threshold, binary prediction, risk level, and model version. Example inputs illustrate the request shape only; do not treat an unrun model as having known performance.

## Evaluation

Accuracy alone is misleading for rare failures. The report includes average precision (PR-AUC), precision, recall, F2, accuracy, and a confusion matrix. Candidate selection and threshold tuning use validation data; the test set is held out for final evaluation. Results are written to artifacts/metrics.json after training.

## Structure

~~~text
app/                 FastAPI service and schemas
src/data.py          Download and prepare UCI data
src/train.py         Train, compare, tune threshold, evaluate
tests/               API and feature-safety tests
docs/MODEL_CARD.md   Intended use and limitations
dashboard.py         Streamlit client
Dockerfile           Containerized API
.github/workflows/   CI tests
~~~

## Docker

Train first, then:
~~~bash
docker build -t forgeguard .
docker run --rm -p 8000:8000 forgeguard
~~~

## Before real deployment

1. Obtain permissioned sensor histories from the target machine fleet.
2. Define the prediction lead time and the cost of missed failures versus false alarms.
3. Validate chronologically and by machine ID.
4. Calibrate probabilities and agree on thresholds with maintenance experts.
5. Monitor drift and confirmed outcomes; shadow-deploy before operational use.

Project code: MIT. The UCI dataset has its own CC BY 4.0 license and is downloaded at runtime, not redistributed here.
