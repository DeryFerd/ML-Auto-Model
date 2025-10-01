# ==============================================================================
# 1. IMPORTS
# ==============================================================================
import os
import pandas as pd
import joblib
import time
import kaggle
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.metrics import recall_score

# ==============================================================================
# Fungsi setup, download, dan preprocess (TIDAK ADA PERUBAHAN)
# ==============================================================================
def setup_kaggle_api():
    print("--- Mengatur Kaggle API ---")
    if not os.path.exists('kaggle.json'):
        print("Pastikan Anda sudah mengunggah 'kaggle.json' ke root direktori.")
        return False
    os.makedirs(os.path.expanduser('~/.kaggle'), exist_ok=True)
    os.system('cp kaggle.json ~/.kaggle/')
    os.system('chmod 600 ~/.kaggle/kaggle.json')
    return True

def download_and_prepare_data():
    print("--- Mengunduh dan Mempersiapkan Data ---")
    dataset_name = 'janiobachmann/bank-marketing-dataset'
    kaggle.api.dataset_download_files(dataset_name, path='.', unzip=True)
    df = pd.read_csv('bank.csv') 
    return df

def preprocess_data(df):
    print("--- Melakukan Preprocessing Data ---")
    df.drop_duplicates(inplace=True)
    df['deposit'] = df['deposit'].map({'yes': 1, 'no': 0})
    for col in ['job', 'education']:
        mode_value = df[col].mode()[0]
        df[col] = df[col].replace('unknown', mode_value)
    education_mapper = {'primary': 1, 'secondary': 2, 'tertiary': 3}
    df['education'] = df['education'].map(education_mapper)
    cols_to_encode = [
        'job', 'marital', 'default', 'housing', 
        'loan', 'contact', 'month', 'poutcome'
    ]
    df = pd.get_dummies(df, columns=cols_to_encode, drop_first=True)
    return df

# ==============================================================================
# BAGIAN YANG DIPERBARUI (STRUKTUR LEBIH SIMPLE)
# ==============================================================================
def run_model_contest_with_mlflow(df):
    """Menjalankan training dan evaluasi untuk semua model dengan MLflow tracking."""
    print("--- Memulai Kontes Model dengan MLflow (Struktur Simple) ---")
    
    X = df.drop('deposit', axis=1)
    y = df['deposit']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    models = {
        'Logistic Regression': LogisticRegression(random_state=42),
        'Decision Tree': DecisionTreeClassifier(random_state=42),
        'Random Forest': RandomForestClassifier(random_state=42, n_jobs=-1),
        'SVM': SVC(random_state=42, probability=True),
        'XGBoost': XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='logloss'),
        'LightGBM': LGBMClassifier(random_state=42),
        'CatBoost': CatBoostClassifier(random_state=42, verbose=0)
    }

    mlflow.set_experiment("Bank Marketing Classification")
    mlflow.autolog(log_models=True, disable_for_unsupported_versions=True)

    with mlflow.start_run(run_name="Model Contest Run V2") as run:
        print(f"MLflow Run ID: {run.info.run_id}")
        
        best_recall = -1
        best_model_name = ""
        best_model_obj = None

        for model_name, model in models.items():
            print(f"--- Training {model_name} ---")
            
            # Train dan Prediksi
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            
            recall = recall_score(y_test, y_pred)
            
            # Lacak model terbaik secara manual
            if recall > best_recall:
                best_recall = recall
                best_model_name = model_name
                best_model_obj = model
        
        # Autolog akan mencatat semua model sebagai artefak
        # Kita register model terbaik secara manual di akhir
        print(f"\n🏆 Pemenang berdasarkan Recall adalah: {best_model_name} (Recall: {best_recall:.4f})")
        
        # Log model terbaik dengan nama spesifik 'best_model'
        mlflow.sklearn.log_model(sk_model=best_model_obj, artifact_path="best_model")
        
        # Register model dari artefak yang baru saja kita log
        model_uri = f"runs:/{run.info.run_id}/best_model"
        registered_model = mlflow.register_model(model_uri=model_uri, name=best_model_name)
        print(f"\n✅ Model '{best_model_name}' versi {registered_model.version} berhasil diregister!")

        # Simpan scaler
        joblib.dump(scaler, 'scaler.pkl')
        mlflow.log_artifact('scaler.pkl')
        print("✅ Scaler (scaler.pkl) berhasil disimpan sebagai artefak di MLflow.")

# ==============================================================================
# SCRIPT UTAMA
# ==============================================================================
if __name__ == "__main__":
    if setup_kaggle_api():
        dataframe = download_and_prepare_data()
        preprocessed_df = preprocess_data(dataframe)
        run_model_contest_with_mlflow(preprocessed_df)