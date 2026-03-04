import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import time

st.set_page_config(page_title="Dynamic Customer Intelligence", layout="wide")

st.title("Customer Churn & Revenue Intelligence Platform")
st.markdown("Upload customer data to instantly predict churn, calculate revenue at risk, and generate retention strategies.")

# Cache the models so they aren't reloaded every interaction
@st.cache_resource
def load_models():
    try:
        preprocessor = joblib.load('preprocessor.pkl')
        model = joblib.load('xgboost_model.pkl')
        return preprocessor, model
    except Exception as e:
        return None, None

preprocessor, model = load_models()

# PHASE 1: Add CSV Upload Feature
st.header("📂 Upload Customer Dataset (CSV)")
uploaded_file = st.file_uploader("Upload Customer CSV", type=["csv"])
st.markdown("Supported Format: CSV | Required Columns: `tenure`, `MonthlyCharges`, `Contract`, `InternetService`, `TechSupport`, `Churn`")

if uploaded_file is not None:
    # 🎨 PHASE 8: Spinner while model predicts & loads
    with st.spinner("Analyzing dataset and calculating predictions..."):
        time.sleep(1) # Small delay for the user experience success animation
        df_raw = pd.read_csv(uploaded_file)
        
        # We also want to support the raw kaggle dataset names just in case they uploaded telco.csv directly
        # Let's map them to the names we want if they exist.
        rename_mapping = {
            'Tenure in Months': 'tenure',
            'Monthly Charge': 'MonthlyCharges',
            'Contract Type': 'Contract',
            'Internet Type': 'InternetService',
            'Premium Tech Support': 'TechSupport',
            'Churn Label': 'Churn',
            'Customer ID': 'CustomerID'
        }
        df_raw.rename(columns=rename_mapping, inplace=True)

        # Validate Required Columns
        required_cols = ['tenure', 'MonthlyCharges', 'Contract', 'InternetService', 'TechSupport', 'Churn']
        missing = [c for c in required_cols if c not in df_raw.columns]
        
        if len(missing) > 0:
            st.error(f"Required columns missing: {', '.join(missing)}. Please upload a valid churn dataset.")
            st.stop()
        
        # Process the dataframe
        df = df_raw.copy()
        
        # Fill Generic Fields for the Pipeline if Missing
        if 'Gender' not in df.columns: df['Gender'] = 'Male'
        if 'Age' not in df.columns: df['Age'] = 45
        if 'Payment Method' not in df.columns: df['Payment Method'] = 'Credit Card'
        if 'Streaming Services' not in df.columns:
            stream_cols = ['Streaming TV', 'Streaming Movies', 'Streaming Music']
            if all(c in df.columns for c in stream_cols):
                 df['Streaming Services'] = df[stream_cols].apply(lambda x: 'Yes' if 'Yes' in x.values else 'No', axis=1)
            else:
                 df['Streaming Services'] = 'No'
        if 'TotalCharges' not in df.columns:
            if 'Total Charges' in df.columns:
                 df['TotalCharges'] = df['Total Charges']
            else:
                 df['TotalCharges'] = df['MonthlyCharges'] * df['tenure']
                 
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce').fillna(0)

        # Ensure correct column names for Preprocessor
        # Model expects ['Gender', 'Contract Type', 'Payment Method', 'Internet Service', 'Tech Support', 'Streaming Services', 'Age', 'Tenure', 'MonthlyCharges', 'TotalCharges']
        # We map our current subset back to the exact names the preprocessor used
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

        # 🧠 PHASE 2: Auto Run Model on Uploaded Data
        if preprocessor and model:
            try:
                # 1. Preprocess data
                X_processed = preprocessor.transform(X_df)
                # 2. Predict churn probability
                df["Churn_Probability"] = model.predict_proba(X_processed)[:,1]
            except Exception as e:
                st.error(f"Preprocessing/Prediction failed: {e}")
                st.stop()
        else:
            st.error("Prediction models (xgboost_model.pkl, preprocessor.pkl) are not loaded. Cannot run ML pipeline.")
            st.stop()
            
        # 💰 PHASE 3: Calculate Revenue Impact Automatically
        df["Revenue_at_Risk"] = df["MonthlyCharges"] * 12 * df["Churn_Probability"]

        def risk_band(p):
            if p >= 0.5:
                return "High"
            elif p >= 0.2:
                return "Medium"
            else:
                return "Low"

        df["Risk_Level"] = df["Churn_Probability"].apply(risk_band)

        # 🎯 PHASE 6: Auto Retention Recommendation Engine
        def get_retention_action(row):
            if row['Risk_Level'] == 'Low': 
                return "No immediate action required"
            recs = []
            
            # Implementation of specific rules
            if row['Contract'] == 'Month-to-Month':
                recs.append("Recommend 1-year discount")
            if row['TechSupport'] == 'No':
                recs.append("Bundle premium support")
            if row['tenure'] < 12:
                recs.append("Trigger onboarding campaign")
            if row['MonthlyCharges'] > 80:
                recs.append("Offer tier discount")
                
            if not recs:
                recs.append("Send standard retention email")
                
            return " | ".join(recs)

        df["Suggested Action"] = df.apply(get_retention_action, axis=1)

    # 🎨 PHASE 8: Success animation
    st.success("Analysis Complete! Intelligence Engine has successfully processed the dataset.")
    st.balloons()
    
    # 🛡 PHASE 7: Add Data Summary Section
    st.markdown("### Data Summary")
    st.markdown("✔ File Loaded Successfully")
    st.markdown(f"✔ **Records:** {len(df):,}")
    st.markdown(f"✔ **Columns:** {len(df.columns):,}")
    st.markdown(f"✔ **Missing Values:** {df.isnull().sum().sum():,}")
    st.divider()

    # 📊 PHASE 4: Make Dashboard Dynamic
    st.subheader("Executive KPIs")
    
    total_customers = len(df)
    
    # Calculate historical churn rate based on provided column
    if set(df['Churn'].unique()).issubset({'Yes', 'No'}):
        churn_rate = len(df[df['Churn'] == 'Yes']) / total_customers
    else:
        # If binary 1/0
        churn_rate = df['Churn'].astype(float).mean()

    high_risk_count = len(df[df['Risk_Level'] == 'High'])
    total_revenue_at_risk = df['Revenue_at_Risk'].sum()
    
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Customers", f"{total_customers:,}")
    m2.metric("Historical Churn Rate", f"{churn_rate:.1%}")
    m3.metric("High Priority Risks", f"{high_risk_count:,}")
    m4.metric("Total Revenue at Risk", f"${total_revenue_at_risk:,.0f}")
    
    st.divider()

    # 📈 PHASE 5: Dynamic Visualizations
    st.subheader("Dynamic Visualizations")
    
    r1_col1, r1_col2 = st.columns(2)
    
    with r1_col1:
        # 1. Churn by Contract Type
        fig1 = px.histogram(df, x='Contract', color='Churn', title='Churn by Contract Type', barmode='group')
        st.plotly_chart(fig1, use_container_width=True)
        
    with r1_col2:
        # 2. Revenue at Risk Distribution
        risk_summary = df.groupby('Risk_Level')['Revenue_at_Risk'].sum().reset_index()
        fig2 = px.pie(risk_summary, values='Revenue_at_Risk', names='Risk_Level', title='Revenue at Risk Distribution')
        st.plotly_chart(fig2, use_container_width=True)
        
    r2_col1, r2_col2 = st.columns(2)
    
    with r2_col1:
        # 3. Avg Churn Probability by Internet Type
        avg_risk = df.groupby('InternetService')['Churn_Probability'].mean().reset_index()
        fig3 = px.bar(avg_risk, x='InternetService', y='Churn_Probability', title='Avg Churn Probability by Internet Type')
        fig3.layout.yaxis.tickformat = ',.1%'
        st.plotly_chart(fig3, use_container_width=True)
        
    with r2_col2:
        # Supplemental Chart
        fig4 = px.box(df, x='Risk_Level', y='tenure', color='Risk_Level', title='Tenure vs Risk Level')
        st.plotly_chart(fig4, use_container_width=True)
        
    st.divider()
    
    st.subheader("High Risk Customers & Retention Recommendations")
    high_risk_df = df[df['Risk_Level'] == 'High'].copy()
    
    if len(high_risk_df) > 0:
        display_cols = ['tenure', 'MonthlyCharges', 'Contract', 'Churn_Probability', 'Revenue_at_Risk', 'Suggested Action']
        if 'CustomerID' in df.columns:
            display_cols.insert(0, 'CustomerID')
            
        display_df = high_risk_df[display_cols].copy()
        
        # Format columns for display
        display_df['Churn_Probability'] = display_df['Churn_Probability'].map('{:.1%}'.format)
        display_df['Revenue_at_Risk'] = display_df['Revenue_at_Risk'].map('${:,.0f}'.format)
        
        st.dataframe(display_df.head(100), use_container_width=True)
    else:
        st.info("No high-risk customers identified in this dataset!")
        
    st.divider()
    
    # 🎨 PHASE 8: Download Buttons
    st.subheader("Export Data")
    c1, c2, c3 = st.columns(3)
    
    with c1:
        processed_csv = df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="Download Processed Dataset",
            data=processed_csv,
            file_name="processed_intelligence_data.csv",
            mime="text/csv"
        )
    with c2:
        hr_csv = high_risk_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="Download High Risk List",
            data=hr_csv,
            file_name="high_risk_customers.csv",
            mime="text/csv"
        )
    with c3:
        report_df = df.groupby('Risk_Level').agg(
            Customer_Count=('Risk_Level', 'count'),
            Revenue_at_Risk=('Revenue_at_Risk', 'sum'),
            Avg_Churn_Probability=('Churn_Probability', 'mean')
        ).reset_index()
        report_csv = report_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="Download Revenue Risk Report",
            data=report_csv,
            file_name="revenue_impact_report.csv",
            mime="text/csv"
        )

else:
    st.info("Awaiting CSV upload...")
    st.write("To test this functionality, upload the standard `telco.csv` file from your project directory.")
