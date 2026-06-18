# Customer Churn Prediction API

End-to-end ML deployment project for predicting telecom customer churn using a REST API.

## Project stack
- Python
- Scikit-learn
- FastAPI
- Docker
- Google Cloud Run

## Project structure
```text
churn_prediction_api_project/
├── app/
│   ├── main.py
│   └── schema.py
├── data/
│   └── sample_churn_data.csv
├── models/
│   └── .gitkeep
├── train_model.py
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── sample_request.json
└── README.md
```

## 1. Train the model locally

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate

pip install -r requirements.txt
python train_model.py
```

This creates:
- `models/churn_model.joblib`
- `models/metrics.json`

## 2. Run the FastAPI app locally

```bash
uvicorn app.main:app --reload
```

Open:
```text
http://127.0.0.1:8000/docs
```

## 3. Test prediction locally

Use API key: `demo-key-123`

```bash
curl -X POST "http://127.0.0.1:8000/predict" ^
  -H "Content-Type: application/json" ^
  -H "x-api-key: demo-key-123" ^
  -d @sample_request.json
```

For macOS/Linux, replace `^` with `\`.

## 4. Build and test Docker image

```bash
docker build -t churn-api .
docker run -p 8080:8080 -e API_KEY=demo-key-123 churn-api
```

Test:
```bash
curl -X POST "http://localhost:8080/predict" \
  -H "Content-Type: application/json" \
  -H "x-api-key: demo-key-123" \
  -d @sample_request.json
```

## 5. Deploy to Google Cloud Run

Set variables:

```bash
gcloud auth login
gcloud config set project YOUR_PROJECT_ID
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com
```

Deploy directly from source:

```bash
gcloud run deploy churn-prediction-api \
  --source . \
  --region us-central1 \
  --allow-unauthenticated \
  --set-env-vars API_KEY=demo-key-123
```

After deployment, Google Cloud Run prints a service URL.

## 6. Test deployed API

```bash
curl -X POST "YOUR_CLOUD_RUN_URL/predict" \
  -H "Content-Type: application/json" \
  -H "x-api-key: demo-key-123" \
  -d @sample_request.json
```

## API endpoints

### GET /
Returns API status.

### GET /health
Returns health check.

### POST /predict
Accepts customer attributes and returns:
- predicted churn class
- churn probability
- model version

## Example response

```json
{
  "prediction": "Yes",
  "churn_probability": 0.71,
  "model_version": "1.0"
}
```

## Screenshots to include in report
1. Training script output
2. FastAPI Swagger page `/docs`
3. Successful local `/predict` test
4. Docker running locally
5. Cloud Run deployed service page
6. Successful deployed API prediction
