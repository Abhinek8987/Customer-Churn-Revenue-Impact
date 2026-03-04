# Executive Dashboard & Business Summary Report
**Project:** Customer Churn & Revenue Impact Intelligence System
**Industry:** Telecommunications / SaaS

![Dashboard Overview](Screenshot/dashboard_page_1.png)

## Executive Summary
This report outlines the insights from the Customer Churn & Revenue Intelligence platform. Our analysis identified the key drivers of customer attrition and built an AI-driven predictive model (XGBoost) to identify exactly which at-risk customers to target, enabling a proactive retention strategy. 

By calculating the precise Revenue Impact for each customer, this intelligence system ensures that marketing and customer success resources are deployed where they have the highest financial ROI.

## 1. Key Business Drivers of Churn
Using Exploratory Data Analysis (EDA) on the Telco Churn Dataset, we uncovered several distinct patterns driving customer attrition:

* **Contract Type:** Customers on Month-to-Month contracts exhibit significantly higher churn rates compared to those on 1-year or 2-year contracts.
* **Monthly Charges:** There is a clear correlation between higher monthly charges and higher churn probability. Customers paying premium prices without perceived corresponding value are highly susceptible to competitor offers.
* **Customer Tenure:** Tenure strongly reduces churn probability. The first 6-12 months are the highest risk period. Customers who stay past the first year demonstrate much higher loyalty.
* **Technical Support:** Customers lacking premium tech support are more likely to churn, indicating that unresolved technical issues or a lack of proactive support heavily influence the decision to leave.

![Key Business Drivers](Screenshot/dashboard_page_2.png)
![Churn Drivers Analysis](Screenshot/dashboard_page_3.png)

## 2. Predictive Intelligence Model (XGBoost)
To move from reactive to predictive analysis, we trained an advanced **XGBoost Classifier**.
* **Features Used:** Demographic data, account information, services signed up for (Tech Support, Streaming), and billing details.
* **Model Output:** A calibrated **Churn Probability (0% to 100%)** for each active customer.
* **Performance:** Evaluated rigorously on Precision, Recall, and ROC-AUC. High recall ensures we don't miss at-risk customers, while strong precision ensures marketing dollars are not wasted on unneeded retention offers.

![Model Performance](Screenshot/dashboard_page_4.png)

## 3. Revenue Impact Calculation
Traditional churn metrics focus on headcount. This system prioritizes **Revenue at Risk**.
* **Formula:** `Revenue Loss = MonthlyCharges × 12 × Churn Probability`
* **Risk Bands:** Customers were segmented into Low (0–20%), Medium (20–50%), and High (50%+) risk bands based on their churn probability.
* By aggregating the Revenue Loss in the High and Medium risk bands, executives can instantly see the **Total Retention Opportunity Value**.

![Revenue Impact](Screenshot/dashboard_page_5.png)

## 4. Automated Retention Strategy Engine
Instead of a one-size-fits-all approach, the platform dynamically tailors retention strategies based on the *reasons* a specific customer is likely to churn:
* **High Monthly Price Risk:** Triggers automated tier discount offers or bundling options to increase perceived value.
* **Short Tenure Risk:** Triggers immediate onboarding support, educational drip campaigns, and welcome calls.
* **Tech Support Deficit:** Recommends bundling premium tech support at a temporary discounted rate to prevent technical frustration.
* **Contract Vulnerability (Month-to-Month):** Recommends pitching a 1-year contract with an attractive 10-15% discount for locking in.

![Strategy Engine](Screenshot/dashboard_page_6.png)

## 5. Web Platform / Executive Tech Dashboard
To operationalize these insights, the intelligence platform provides a live Executive Dashboard (built via Flask and modern JavaScript charting).
**Key Metrics Monitored:**
* Total Customers & Active Base
* Total Revenue at Risk & High-Risk Count
* Retention Opportunity Value
* Estimated CLV & CAC bounds

**Visualizations included:**
1. Churn by Contract Type & Tenure Bucket
2. Revenue at Risk Scatter Plot
3. SHAP Model Importance Drivers
4. Risk Heatmap of Churn Probability by Charge vs Tenure

![Executive Tech Dashboard](Screenshot/dashboard_page_7.png)

## 6. System Architecture Diagram

![System Architecture](Screenshot/system_architecture.png)

## 7. How to Run (Local Installation)

> [!IMPORTANT]
> **Follow these steps exactly to run the dashboard on your local machine.** Ensure you have **Python 3.9+** installed.

### 🚀 Step 1: Clone the Repository
```bash
git clone https://github.com/Abhinek8987/Customer-Churn-Revenue-Impact.git
cd "Customer-Churn-Revenue-Impact/flask-dashboard"
```

### 🛠️ Step 2: Create a Virtual Environment (Recommended)
```bash
# Create the environment
python -m venv venv

# Activate on Windows:
venv\Scripts\activate

# Activate on macOS/Linux:
source venv/bin/activate
```

### 📦 Step 3: Install Dependencies
```bash
pip install pandas flask xgboost scikit-learn shap matplotlib reportlab
```

### ▶️ Step 4: Run the Application
```bash
python app.py
```
*The terminal will display `Running on http://127.0.0.1:5000`.*

### 🌐 Step 5: Access the Dashboard
Open your web browser and navigate to: **[http://127.0.0.1:5000](http://127.0.0.1:5000)**

### 📄 Step 6: Generate Insights and PDF
From the dashboard, upload `test_data.csv` (or the raw `telco.csv` file from the root directory) to view the live analytics. Click the **Export PDF report** button at the top to generate your executive summary!

---
**Consulting Notes:** 
The predictive capabilities of this platform represent an estimated 15-20% reduction in churn if the retention recommendations are actively integrated into CRM workflows (e.g., Salesforce, HubSpot). The focus on Revenue Impact over mere headcounts ensures maximum financial efficiency for the Customer Success team.
