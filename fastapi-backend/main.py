import os
import io
import time
import uuid
import pandas as pd
import numpy as np
import joblib
import shap
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.calibration import calibration_curve
import uvicorn

app = FastAPI(title="Customer Intelligence API", version="2.0")

# Allow CORS for React Frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # In production update array to specific domains
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load machine learning models
try:
    preprocessor = joblib.load('../preprocessor.pkl')
    model = joblib.load('../xgboost_model.pkl')
    
    # Initialize SHAP explainer globally for the XGBoost model
    shap_explainer = shap.TreeExplainer(model)
    print("✅ Models and SHAP Explainer loaded successfully.")
except Exception as e:
    print(f"❌ Error loading models: {e}")
    preprocessor, model, shap_explainer = None, None, None

# In-memory store (Replace with Redis in Production)
DATA_STORE = {}

def risk_band(p):
    if p >= 0.5: return "High"
    elif p >= 0.2: return "Medium"
    else: return "Low"

def get_retention_action(row):
    if row['Risk_Level'] == 'Low': 
        return "No immediate action required"
    recs = []
    if row['Contract'] == 'Month-to-Month': recs.append("Recommend 1-year discount")
    if row['TechSupport'] == 'No': recs.append("Bundle premium support")
    if row['tenure'] < 12: recs.append("Trigger onboarding campaign")
    if row['MonthlyCharges'] > 80: recs.append("Offer tier discount")
    if not recs:
        recs.append("Send standard retention email")
    return " | ".join(recs)

@app.get("/")
def health_check():
    return {"status": "ok", "message": "Enterprise Customer Intelligence API Active"}

@app.post("/api/upload")
async def upload_dataset(file: UploadFile = File(...)):
    if not file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail="Invalid file format.")
    
    contents = await file.read()
    try:
        df_raw = pd.read_csv(io.BytesIO(contents))
    except Exception as e:
        raise HTTPException(status_code=400, detail="Error reading CSV file.")

    session_id = str(uuid.uuid4())
    
    # Check mapping for kaggle standard
    rename_mapping = {
        'Tenure in Months': 'tenure',
        'Monthly Charge': 'MonthlyCharges',
        'Total Charges': 'TotalCharges',
        'Contract Type': 'Contract',
        'Internet Type': 'InternetService',
        'Premium Tech Support': 'TechSupport',
        'Churn Label': 'Churn',
        'Customer ID': 'CustomerID'
    }
    df_raw.rename(columns=rename_mapping, inplace=True)
    
    # Defensive processing structure matching Flask logic
    required_cols = ['tenure', 'MonthlyCharges', 'Contract', 'InternetService', 'TechSupport', 'Churn']
    missing = [c for c in required_cols if c not in df_raw.columns]
    if missing:
        raise HTTPException(status_code=400, detail=f"Required columns missing: {', '.join(missing)}")
    
    df = df_raw.copy()
    if 'Gender' not in df.columns: df['Gender'] = 'Male'
    if 'Age' not in df.columns: df['Age'] = 45
    if 'Payment Method' not in df.columns: df['Payment Method'] = 'Credit Card'
    if 'Streaming Services' not in df.columns:
        stream_cols = ['Streaming TV', 'Streaming Movies', 'Streaming Music']
        if all(c in df.columns for c in stream_cols):
            df['Streaming Services'] = df[stream_cols].apply(lambda x: 'Yes' if 'Yes' in x.values else 'No', axis=1)
        else:
            df['Streaming Services'] = 'No'
    
    if 'TotalCharges' not in df.columns or df['TotalCharges'].isnull().all():
        df['TotalCharges'] = df['MonthlyCharges'] * df['tenure']
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce').fillna(0)
    
    # Format X_df for preprocessor
    X_df = pd.DataFrame()
    X_df['Gender'] = df['Gender']
    X_df['Contract Type'] = df['Contract']
    X_df['Payment Method'] = df['Payment Method']
    X_df['Internet Service'] = df['InternetService']
    X_df['Tech Support'] = df['TechSupport']
    X_df['Streaming Services'] = df['Streaming Services']
    X_df['Age'] = df['Age']
    X_df['Tenure'] = df['tenure']
    X_df['MonthlyCharges'] = df['MonthlyCharges']
    X_df['TotalCharges'] = df['TotalCharges']
    
    # 1. Align columns
    training_columns = ['Gender', 'Age', 'Tenure', 'MonthlyCharges', 'TotalCharges', 
                        'Contract Type', 'Payment Method', 'Internet Service', 
                        'Tech Support', 'Streaming Services']
    X_df = X_df.reindex(columns=training_columns, fill_value=0)
    
    # 2. Convert categories to string defensively
    cat_columns = ['Gender', 'Contract Type', 'Payment Method', 'Internet Service', 'Tech Support', 'Streaming Services']
    for col in cat_columns:
        # Standardize contract variations
        if col == 'Contract Type':
            X_df[col] = X_df[col].astype(str).str.replace('Two year', 'Two Year', case=False).replace('2 year', 'Two Year', case=False)
        else:
            X_df[col] = X_df[col].astype(str)
            
    # 3. Transform and predict
    try:
        X_processed = preprocessor.transform(X_df)
        df["Churn_Probability"] = model.predict_proba(X_processed)[:,1]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"ML Pipeline Transform Error: {str(e)}")
        
    metrics = None
    if 'Churn' in df.columns and set(df['Churn'].unique()).issubset({'Yes', 'No'}):
        y_true = (df['Churn'] == 'Yes').astype(int)
        y_pred = (df["Churn_Probability"] >= 0.5).astype(int)
        
        # Calculate calibration curve
        prob_true, prob_pred = calibration_curve(y_true, df["Churn_Probability"], n_bins=10)
        
        metrics = {
            "roc_auc": float(roc_auc_score(y_true, df['Churn_Probability'])),
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
            "cm": confusion_matrix(y_true, y_pred).tolist(),
            "calibration": {
                "prob_true": prob_true.tolist(),
                "prob_pred": prob_pred.tolist()
            }
        }
    
    df["Revenue_at_Risk"] = df["MonthlyCharges"] * 12 * df["Churn_Probability"]
    df["Risk_Level"] = df["Churn_Probability"].apply(risk_band)
    df["Suggested_Action"] = df.apply(get_retention_action, axis=1)
    
    if 'CustomerID' not in df.columns:
        df.insert(0, 'CustomerID', [f'CUST-{i}' for i in range(len(df))])
        
    # Eager caching
    DATA_STORE[session_id] = {
        "df": df,
        "X_processed": X_processed,
        "metrics": metrics
    }
    
    return {
        "message": "File processed successfully", 
        "session_id": session_id,
        "total_rows": len(df),
        "metrics_available": metrics is not None
    }

@app.get("/api/dashboard/{session_id}")
def get_dashboard(session_id: str):
    if session_id not in DATA_STORE:
        raise HTTPException(status_code=404, detail="Session not found")
        
    store = DATA_STORE[session_id]
    df = store["df"]
    metrics = store["metrics"]
    
    total_customers = len(df)
    churn_rate = len(df[df['Churn'] == 'Yes']) / total_customers if 'Churn' in df.columns else df['Churn_Probability'].mean()
    high_risk_df = df[df['Risk_Level'] == 'High']
    total_revenue_at_risk = float(df['Revenue_at_Risk'].sum())
    high_risk_revenue = float(high_risk_df['Revenue_at_Risk'].sum())
    
    # Revenue loss breakdown
    rev_by_contract = df.groupby('Contract')['Revenue_at_Risk'].sum().to_dict()
    rev_by_internet = df.groupby('InternetService')['Revenue_at_Risk'].sum().to_dict()
    
    # Tenure band
    bins = [0, 12, 24, 48, 60, 100]
    labels = ['0-1y', '1-2y', '2-4y', '4-5y', '5y+']
    df['Tenure_Band'] = pd.cut(df['tenure'], bins=bins, labels=labels, right=False).astype(str)
    rev_by_tenure = df.groupby('Tenure_Band')['Revenue_at_Risk'].sum().to_dict()
    
    # Real Business Layer Estimates
    avg_mrr = df['MonthlyCharges'].mean()
    # Simplified CLV: MRR / Churn Rate
    est_clv = avg_mrr / churn_rate if churn_rate > 0 else avg_mrr * 60
    # Arbitrary CAC vs LTV metric assumption for demo
    est_cac = 150.00 
    
    return {
        "kpis": {
            "total_customers": total_customers,
            "churn_rate": churn_rate,
            "high_risk_count": len(high_risk_df),
            "total_revenue_at_risk": total_revenue_at_risk,
            "high_risk_revenue": high_risk_revenue
        },
        "business_metrics": {
            "rev_by_contract": rev_by_contract,
            "rev_by_internet": rev_by_internet,
            "rev_by_tenure": rev_by_tenure,
            "avg_customer_ltv": float(est_clv),
            "est_cac": est_cac
        },
        "model_metrics": metrics
    }

@app.get("/api/explain/{session_id}")
def get_explainability(session_id: str):
    if session_id not in DATA_STORE:
        raise HTTPException(status_code=404, detail="Session not found")
        
    if not shap_explainer:
        raise HTTPException(status_code=500, detail="SHAP explainer not initialized")
        
    store = DATA_STORE[session_id]
    X_processed = store["X_processed"]
    df = store["df"]
    
    # We will compute SHAP values. To avoid API hang on large files, sample max 500
    sample_size = min(500, X_processed.shape[0])
    X_sample = X_processed[:sample_size]
    shap_values = shap_explainer.shap_values(X_sample)
    
    # Calculate global importance
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    
    # We need to map back to original feature names. 
    # Extract feature names from OneHotEncoder if possible
    feature_names = ["Feature_" + str(i) for i in range(X_processed.shape[1])]
    try:
        num_cols = ['Age', 'Tenure', 'MonthlyCharges', 'TotalCharges']
        cat_ohe = preprocessor.named_transformers_.get('cat')
        cat_cols_out = cat_ohe.get_feature_names_out() if hasattr(cat_ohe, 'get_feature_names_out') else \
                       ["Cat_"+str(i) for i in range(len(feature_names)-len(num_cols))]
        feature_names = num_cols + list(cat_cols_out)
    except:
        pass
        
    importance_dict = {feat: float(val) for feat, val in zip(feature_names, mean_abs_shap)}
    # Sort and take top 10
    top_global = dict(sorted(importance_dict.items(), key=lambda item: item[1], reverse=True)[:10])
    
    return {
        "global_importance": top_global
    }

@app.get("/api/customers/{session_id}")
def get_customers(session_id: str):
    if session_id not in DATA_STORE:
        raise HTTPException(status_code=404, detail="Session not found")
        
    df = DATA_STORE[session_id]["df"]
    # Return formatted JSON records
    records = df[['CustomerID', 'Risk_Level', 'Contract', 'InternetService', 
                  'tenure', 'MonthlyCharges', 'Churn_Probability', 'Revenue_at_Risk', 'Suggested_Action']].to_dict(orient='records')
    return {"customers": records}

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
