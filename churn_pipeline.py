import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import joblib

def load_and_preprocess_data(filepath):
    print("PHASE 2: Data Cleaning")
    df = pd.read_csv(filepath)
    
    # 1. Select specific columns mapping
    df_clean = pd.DataFrame()
    df_clean['CustomerID'] = df['Customer ID']
    df_clean['Gender'] = df['Gender']
    df_clean['Age'] = df['Age']
    df_clean['Tenure'] = df['Tenure in Months']
    df_clean['MonthlyCharges'] = df['Monthly Charge']
    df_clean['TotalCharges'] = pd.to_numeric(df['Total Charges'], errors='coerce')
    df_clean['Contract Type'] = df['Contract']
    df_clean['Payment Method'] = df['Payment Method']
    df_clean['Internet Service'] = df['Internet Type']
    df_clean['Tech Support'] = df['Premium Tech Support']
    
    # Streaming Services: Yes if any streaming service is Yes
    stream_cols = ['Streaming TV', 'Streaming Movies', 'Streaming Music']
    df_clean['Streaming Services'] = df[stream_cols].apply(lambda x: 'Yes' if 'Yes' in x.values else 'No', axis=1)
    
    df_clean['Churn'] = df['Churn Label']
    
    # Handle missing values
    df_clean['TotalCharges'] = df_clean['TotalCharges'].fillna(0) # or mean/median
    
    # Remove duplicates
    df_clean = df_clean.drop_duplicates()
    
    print("Data cleaning complete. Output shape:", df_clean.shape)
    return df_clean

def run_eda(df):
    print("PHASE 3: Exploratory Data Analysis")
    
    # 1. Which contract type has highest churn?
    contract_churn = df.groupby('Contract Type')['Churn'].value_counts(normalize=True).unstack()['Yes']
    print("\nChurn Rate by Contract Type:\n", contract_churn)
    
    # Visualizations
    plt.figure(figsize=(15, 10))
    
    # Churn distribution
    plt.subplot(2, 2, 1)
    sns.countplot(data=df, x='Churn')
    plt.title("Churn Distribution")
    
    # Tenure vs churn
    plt.subplot(2, 2, 2)
    sns.boxplot(data=df, x='Churn', y='Tenure')
    plt.title("Tenure vs Churn")
    
    # Monthly charge vs churn
    plt.subplot(2, 2, 3)
    sns.boxplot(data=df, x='Churn', y='MonthlyCharges')
    plt.title("Monthly Charge vs Churn")
    
    # Correlation heatmap (Numeric only)
    plt.subplot(2, 2, 4)
    numeric_df = df[['Age', 'Tenure', 'MonthlyCharges', 'TotalCharges']]
    numeric_df['Churn_Num'] = df['Churn'].map({'Yes': 1, 'No': 0})
    sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm')
    plt.title("Correlation Heatmap")
    
    plt.tight_layout()
    plt.savefig('eda_visualizations.png')
    plt.close()

def build_model(df):
    print("PHASE 4: Churn Prediction Model")
    X = df.drop(['CustomerID', 'Churn'], axis=1)
    y = df['Churn'].map({'Yes': 1, 'No': 0})
    
    cat_columns = ['Gender', 'Contract Type', 'Payment Method', 'Internet Service', 'Tech Support', 'Streaming Services']
    num_columns = ['Age', 'Tenure', 'MonthlyCharges', 'TotalCharges']
    
    # Preprocessor
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), num_columns),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_columns)
        ])
    
    X_processed = preprocessor.fit_transform(X)
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(X_processed, y, test_size=0.2, random_state=42, stratify=y)
    
    # Logistic Regression
    print("Training Logistic Regression (Baseline)...")
    lr_model = LogisticRegression(max_iter=1000)
    lr_model.fit(X_train, y_train)
    lr_preds = lr_model.predict(X_test)
    
    # XGBoost
    print("Training XGBoost...")
    xgb_model = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
    xgb_model.fit(X_train, y_train)
    
    xgb_preds = xgb_model.predict(X_test)
    xgb_probs = xgb_model.predict_proba(X_test)[:, 1]
    
    print("\n--- XGBoost Evaluation ---")
    print(f"ROC-AUC: {roc_auc_score(y_test, xgb_probs):.4f}")
    print(f"Precision: {precision_score(y_test, xgb_preds):.4f}")
    print(f"Recall: {recall_score(y_test, xgb_preds):.4f}")
    print(f"F1 Score: {f1_score(y_test, xgb_preds):.4f}")
    print("\nConfusion Matrix:\n", confusion_matrix(y_test, xgb_preds))
    
    # Score entire dataset
    full_probs = xgb_model.predict_proba(X_processed)[:, 1]
    df['Churn Probability'] = full_probs
    
    # Save Model and Preprocessor
    joblib.dump(preprocessor, 'preprocessor.pkl')
    joblib.dump(xgb_model, 'xgboost_model.pkl')
    
    return df

def calculate_revenue_impact(df):
    print("PHASE 5: Revenue Impact Calculation")
    
    df['Revenue Loss'] = df['MonthlyCharges'] * 12 * df['Churn Probability']
    
    # Risk Bands
    def assign_risk(prob):
        if prob < 0.20:
            return 'Low'
        elif prob < 0.50:
            return 'Medium'
        else:
            return 'High'
            
    df['Risk Band'] = df['Churn Probability'].apply(assign_risk)
    
    total_loss = df[df['Risk Band'] == 'High']['Revenue Loss'].sum()
    print(f"Total Potential Revenue Loss (High Risk): ${total_loss:,.2f}")
    
    return df

def retention_strategy_engine(df):
    print("PHASE 6: Retention Strategy Engine")
    
    def generate_recommendation(row):
        # Ignore low risk
        if row['Risk Band'] == 'Low':
            return 'No action needed'
            
        recs = []
        if row['MonthlyCharges'] > 80:
            recs.append("Offer tier discount")
        if row['Tenure'] < 6:
            recs.append("Trigger onboarding / welcome call series")
        if row['Tech Support'] != 'Yes':
            recs.append("Bundle premium tech support")
        if row['Contract Type'] == 'Month-to-Month':
            recs.append("Pitch 1-year contract with 10% discount")
            
        if not recs:
            recs.append("Standard retention email")
            
        return " | ".join(recs)
        
    df['Retention Recommendation'] = df.apply(generate_recommendation, axis=1)
    return df

if __name__ == "__main__":
    df_raw = load_and_preprocess_data('telco.csv')
    run_eda(df_raw)
    df_scored = build_model(df_raw)
    df_impact = calculate_revenue_impact(df_scored)
    df_final = retention_strategy_engine(df_impact)
    
    df_final.to_csv('processed_churn_data.csv', index=False)
    print("Pipeline completed. Data exported to 'processed_churn_data.csv'.")
