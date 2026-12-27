# Predictive Maintenance - Engine Health MLOps Project

End-to-end machine learning system that predicts whether an engine is operating
normally (`0`) or requires maintenance (`1`) from six sensor readings. The
repository contains the analysis, data preparation, model tuning, Streamlit
application, Docker image definition, Hugging Face publishing code and the
GitHub Actions pipeline that runs the complete workflow on every push to
`main`.

## Live links

| Asset | Link |
|---|---|
| GitHub repository | https://github.com/subhasish1982-hue/Project-11-Predictive-Maintenance |
| GitHub Actions pipeline | https://github.com/subhasish1982-hue/Project-11-Predictive-Maintenance/actions/workflows/pipeline.yml |
| Interactive browser demo (Hugging Face Static Space) | https://subhasish1982-predictive-maintenance-demo.static.hf.space |
| Hugging Face Space page | https://huggingface.co/spaces/Subhasish1982/predictive-maintenance-demo |
| Model card and artifacts (Hugging Face Model) | https://huggingface.co/Subhasish1982/predictive-maintenance-engine |
| Container image (GitHub Container Registry) | https://github.com/subhasish1982-hue/Project-11-Predictive-Maintenance/pkgs/container/predictive-maintenance |
| Streamlit Community Cloud | Manual one-time deployment (steps below); see `deliverables/screenshots/streamlit_app.png` for the running app |

## Problem statement

Unexpected engine failures create repair costs, downtime and safety risk for
vehicle owners and fleet operators. Sensor readings such as engine speed,
lubrication pressure, fuel pressure, coolant pressure and oil/coolant
temperature carry early signals of mechanical stress. A classifier that turns
those readings into a maintenance alert lets teams act before a breakdown
instead of reacting after one.

The dataset (`data/engine_data.csv`) has 19,535 engine records, six numeric
sensor features and a binary target (`Engine Condition`: 0 = normal, 1 = faulty).
No values are missing and there are no duplicate rows. Class balance is
approximately 37% normal and 63% faulty.

## Project structure

```
.
|-- .github/workflows/pipeline.yml   # 7-job end-to-end MLOps pipeline
|-- .streamlit/config.toml            # Headless Streamlit server configuration
|-- Dockerfile                        # Container image for the Streamlit app
|-- app.py                            # Streamlit user interface
|-- data/engine_data.csv              # Raw registered dataset
|-- deliverables/                     # Output evaluation screenshots and notes
|-- experiments/                      # Tuning log and experiment-run mirror
|-- models/                           # Best model, metrics, report, importances
|-- notebooks/                        # Interim and final executed notebooks
|-- requirements.txt                  # Pinned deployment and pipeline packages
|-- src/config.py                     # Shared constants and paths
|-- src/utils.py                      # Summaries, artifact bundle, metrics, MLflow
|-- src/register_data.py              # Dataset validation and registration
|-- src/prepare_data.py               # Cleaning, split and workflow artifact
|-- src/train_model.py                # Hyperparameter tuning and model selection
|-- src/evaluate_model.py             # Test-set evaluation and artifact writing
|-- src/predict.py                    # Prediction service shared with the app
|-- src/deploy_hf.py                  # Hugging Face Model and Static Space publisher
`-- static_space/                     # Browser demo assets for the Hugging Face Space
```

## Pipeline architecture

The GitHub Actions workflow (`.github/workflows/pipeline.yml`) runs seven jobs
on every push to `main` or manual dispatch:

1. **Data Registration** - validates expected columns, numeric types, binary
   target and prints `artifacts/dataset_summary.json`; uploads it as the
   `dataset-summary` artifact.
2. **Data Preparation** - renames columns to snake_case, drops unwanted or
   constant columns, imputes missing readings with medians, removes duplicate
   rows, performs a stratified 80/20 split (`random_state=42`), saves
   `artifacts/train.csv` and `artifacts/test.csv`, and uploads the
   `train-test-splits` artifact.
3. **Model Training and Tuning** - downloads the split artifact, runs
   `GridSearchCV(cv=3, scoring="roc_auc")` for XGBoost, Random Forest, Decision
   Tree, AdaBoost, Gradient Boosting and Bagging, logs every parameter
   combination to MLflow and `experiments/tuning_results.csv`, selects the
   highest cross-validation ROC-AUC model and saves `models/best_model.pkl`,
   optional native `models/best_model.json`, metadata and tuning artifacts.
4. **Model Evaluation** - reloads the saved model, scores the held-out test
   split, writes `metrics.json`, `evaluation_report.json` and
   `feature_importance.json`, and logs the evaluation run.
5. **Docker Build, Health Check and Push** - builds the image, starts a
   container, probes the Streamlit `/_stcore/health` endpoint and pushes the
   image to GitHub Container Registry.
6. **Publish Model and Demo to Hugging Face** - publishes model artifacts and
   model card to the model repository and deploys the interactive static demo
   whenever the `HF_TOKEN` repository secret is configured (gracefully skipped
   otherwise).
7. **Commit Updated Artifacts to main** - commits refreshed `models/` files,
   tuning results and experiment log to `main` with `[skip ci]` to avoid a
   workflow loop.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/register_data.py
python src/prepare_data.py
python src/train_model.py
python src/evaluate_model.py
streamlit run app.py
```

Open `http://localhost:8501` and adjust the six sensor inputs. A probability at
or above 0.50 predicts `1 - Maintenance Required`; `0.50-0.749` is Moderate and
`0.75+` is High risk. The model's test-set metrics and feature importance are
shown beside the prediction.

## Docker

```bash
docker build -t predictive-maintenance .
docker run --rm -p 8501:8501 predictive-maintenance
```

The image is based on `python:3.11-slim`, installs `libgomp1` for XGBoost,
runs as a non-root user and includes a health check against
`http://localhost:8501/_stcore/health`.

## Deploy the Streamlit app on Streamlit Community Cloud

Streamlit Community Cloud uses an interactive GitHub OAuth login and offers no
headless credential flow, so this one-time step is completed in the browser:

1. Sign in at https://share.streamlit.io with GitHub user
   `subhasish1982-hue`.
2. Click **Create app** -> **Deploy from GitHub** and authorize access to
   `subhasish1982-hue/Project-11-Predictive-Maintenance`.
3. Enter:
   - Repository: `subhasish1982-hue/Project-11-Predictive-Maintenance`
   - Branch: `main`
   - Main file path: `app.py`
   - App URL (optional custom subdomain):
     `subhasish1982-predictive-maintenance`
4. Under **Advanced settings**, select Python `3.11`.
5. Click **Deploy** and wait for the build to finish. The expected public
   address is
   `https://subhasish1982-predictive-maintenance.streamlit.app`.
6. Save a screenshot of the running app as
   `deliverables/screenshots/streamlit_app.png`.

All required files are already at the repository root: `app.py`, the `src/`
package, `requirements.txt`, the committed `models/` artifacts,
`.streamlit/config.toml` and `.streamlit/secrets.toml` is not needed.

## Hugging Face deployment notes

- The interactive demo runs the exported XGBoost trees directly in JavaScript
  in a static Space, so it needs no paid compute and works on the free plan.
- The model repository stores `best_model.pkl`, `best_model.json`, metadata,
  metrics and a model card with usage examples.
- Docker and Gradio Spaces currently require a paid Hugging Face plan
  (HTTP 402 on creation for the free account), so the Docker packaging is
  validated in GitHub Actions and published to GitHub Container Registry
  instead.
- To enable automated Hugging Face publishing from GitHub Actions, add the
  repository secret `HF_TOKEN` at
  `Settings -> Secrets and variables -> Actions -> New repository secret`.
  Without it, job 6 prints a skip message and the pipeline still succeeds.

## Secrets and security

Never commit `gh_token.txt` or `huggingface-token.txt`. They are listed in
`.gitignore` and `.dockerignore`, and the pipeline authenticates to GitHub with
environment-scoped git configuration instead of embedding tokens in remote
URLs. The notebooks read tokens from environment variables, local token files,
Colab Secrets or a hidden prompt, and print only whether a token was found.
The Streamlit app needs no secrets at runtime.

## Output evaluation

- GitHub repository: https://github.com/subhasish1982-hue/Project-11-Predictive-Maintenance
- Executed workflow: https://github.com/subhasish1982-hue/Project-11-Predictive-Maintenance/actions/workflows/pipeline.yml
- Interactive Streamlit-equivalent demo:
  https://subhasish1982-predictive-maintenance-demo.static.hf.space
- Screenshots and checklist: `deliverables/README.md` and
  `deliverables/screenshots/`
