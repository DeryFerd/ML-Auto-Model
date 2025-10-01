import pandas as pd
import mlflow
import joblib
from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
from prometheus_fastapi_instrumentator import Instrumentator # <-- 1. IMPORT BARU

# Inisialisasi aplikasi FastAPI
app = FastAPI(title="Bank Marketing Prediction API", version="1.0")

# --- 2 & 3. PASANG & EXPOSE REPORTER METRIK ---
Instrumentator().instrument(app).expose(app)
# -----------------------------------------------

@app.on_event("startup")
def load_model_and_scaler():
    global scaler, model, model_columns
    
    model_name = "LightGBM"
    model_stage = "None"
    
    print(f"Memuat model '{model_name}' versi '{model_stage}' dari MLflow Registry...")
    
    try:
        model = mlflow.pyfunc.load_model(model_uri=f"models:/{model_name}/{model_stage}")
        
        client = mlflow.tracking.MlflowClient()
        latest_version = client.get_latest_versions(name=model_name, stages=[model_stage])[0]
        run_id = latest_version.run_id
        
        client.download_artifacts(run_id=run_id, path="scaler.pkl", dst_path=".")
        scaler = joblib.load("scaler.pkl")
        
        model_columns = list(scaler.get_feature_names_out())
        
        print("✅ Model, Scaler, dan daftar kolom berhasil dimuat.")
    except Exception as e:
        print(f"❌ Terjadi kesalahan saat memuat model: {e}")
        raise RuntimeError("Gagal memuat model dari MLflow.")

# --- 2. DEFINISIKAN SKEMA DATA INPUT DENGAN PYDANTIC ---
class PredictionInput(BaseModel):
    age: int; job: str; marital: str; education: str; default: str; balance: int
    housing: str; loan: str; contact: str; day: int; month: str; duration: int
    campaign: int; pdays: int; previous: int; poutcome: str
    
    class Config:
        json_schema_extra = {
            "example": {
                "age": 42, "job": "management", "marital": "married", "education": "tertiary",
                "default": "no", "balance": 1500, "housing": "yes", "loan": "no",
                "contact": "cellular", "day": 15, "month": "may", "duration": 300,
                "campaign": 1, "pdays": -1, "previous": 0, "poutcome": "unknown"
            }
        }

# --- 3. BUAT ENDPOINT PREDIKSI ---
@app.post("/predict")
def predict(data: PredictionInput):
    input_df = pd.DataFrame([data.model_dump()])

    # 1. Ordinal Encoding
    education_mapper = {'primary': 1, 'secondary': 2, 'tertiary': 3, 'unknown': 2}
    input_df['education'] = input_df['education'].map(education_mapper)
    
    # 2. One-Hot Encoding
    input_encoded = pd.get_dummies(input_df)
    # Gunakan daftar kolom yang sudah kita simpan dari scaler
    input_reindexed = input_encoded.reindex(columns=model_columns, fill_value=0)
    
    # Pastikan urutan kolom sama persis
    input_reindexed = input_reindexed[model_columns]
    
    # 3. Scaling
    input_scaled = scaler.transform(input_reindexed)
    
    # 4. Prediksi
    prediction = model.predict(input_scaled)
    result = int(prediction[0])
    
    return {
        "prediction": result,
        "label": "Deposit" if result == 1 else "No Deposit"
    }

@app.get("/")
def read_root():
    return {"status": "API is running"}