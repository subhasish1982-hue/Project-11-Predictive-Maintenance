# Deliverables and Output Evaluation

This folder collects the evidence that maps each rubric requirement to a
concrete artifact.

## Rubric evidence map

| Rubric item | Evidence |
|---|---|
| Master folder with `data/engine_data.csv` | Repository root + `data/engine_data.csv` (19,535 rows, 7 columns) |
| Dataset validation script and summary | `src/register_data.py`, `artifacts/dataset_summary.json`, `artifacts/preparation_report.json` |
| Exploratory data analysis | Executed final notebook, EDA sections 3.1-3.6, with inline charts and written insights |
| Data cleaning and train/test split | `src/prepare_data.py`, `artifacts/train.csv`, `artifacts/test.csv` |
| Workflow artifact handoff | `artifacts/train-test-splits.zip`, GitHub Actions artifact `train-test-splits` |
| Model building and tuning with tracking | `src/train_model.py`, `experiments/tuning_results.csv`, `experiments/experiment_runs.json`, MLflow run summaries |
| Saved best model | `models/best_model.pkl`, `models/best_model.json`, `models/model_metadata.json` |
| Model evaluation | `src/evaluate_model.py`, `models/metrics.json`, `models/evaluation_report.json`, `models/feature_importance.json` |
| Streamlit app loading the committed model | `app.py`, `src/predict.py`, `models/best_model.pkl` |
| Dependencies file | `requirements.txt` |
| Docker packaging | `Dockerfile`, `.dockerignore`, `.streamlit/config.toml`, GHCR image built by job 5 |
| Live deployment | Hugging Face Static Space demo; Streamlit Community Cloud manual deployment steps in README |
| GitHub Actions pipeline | `.github/workflows/pipeline.yml` with 7 dependent jobs, artifact handoff and automatic artifact commit to `main` |
| Output evaluation screenshots | `deliverables/screenshots/` (repository structure, Actions run, Streamlit app, Hugging Face demo) |
| Actionable insights and recommendations | Final notebook section 10 and interim notebook section 7 |

## Screenshots

The `screenshots/` directory contains the output-evaluation images embedded in
the final notebook:

- `github_repo_structure.png` - repository root and folder tree after the
  pipeline has pushed files and committed refreshed artifacts.
- `github_actions_workflow.png` - completed end-to-end workflow run showing the
  seven jobs.
- `streamlit_app.png` - running Streamlit application loaded from the
  committed model (local preview used until the one-time Community Cloud
  deployment is completed by the account owner).
- `huggingface_demo.png` - live interactive Static Space demo.

Run metadata (run id, URL, job conclusions, artifacts) is stored in
`deliverables/workflow_run_summary.json` by the final notebook.

## Streamlit Community Cloud checklist

1. Sign in to https://share.streamlit.io with the repository owner GitHub
   account.
2. Deploy `subhasish1982-hue/Project-11-Predictive-Maintenance`, branch `main`,
   file `app.py`, Python 3.11.
3. Copy the public URL into the final report and replace
   `deliverables/screenshots/streamlit_app.png` with a screenshot of that URL.

## Key links

- GitHub repository: https://github.com/subhasish1982-hue/Project-11-Predictive-Maintenance
- Actions workflow: https://github.com/subhasish1982-hue/Project-11-Predictive-Maintenance/actions/workflows/pipeline.yml
- Hugging Face demo: https://subhasish1982-predictive-maintenance-demo.static.hf.space
- Hugging Face model: https://huggingface.co/Subhasish1982/predictive-maintenance-engine
