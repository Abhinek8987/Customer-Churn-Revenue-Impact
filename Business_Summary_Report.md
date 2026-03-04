# Executive Dashboard & Business Summary Report
**Project:** Customer Churn & Revenue Impact Intelligence System
**Industry:** Telecommunications / SaaS

---

## Executive Summary
This report outlines the insights from the Customer Churn & Revenue Intelligence platform. Our analysis identified the key drivers of customer attrition and built an AI-driven predictive model (XGBoost) to identify exactly which at-risk customers to target, enabling a proactive retention strategy. 

By calculating the precise Revenue Impact for each customer, this intelligence system ensures that marketing and customer success resources are deployed where they have the highest financial ROI.

## 1. Key Business Drivers of Churn
Using Exploratory Data Analysis (EDA) on the Telco Churn Dataset, we uncovered several distinct patterns driving customer attrition:

* **Contract Type:** Customers on Month-to-Month contracts exhibit significantly higher churn rates compared to those on 1-year or 2-year contracts.
* **Monthly Charges:** There is a clear correlation between higher monthly charges and higher churn probability. Customers paying premium prices without perceived corresponding value are highly susceptible to competitor offers.
* **Customer Tenure:** Tenure strongly reduces churn probability. The first 6-12 months are the highest risk period. Customers who stay past the first year demonstrate much higher loyalty.
* **Technical Support:** Customers lacking premium tech support are more likely to churn, indicating that unresolved technical issues or a lack of proactive support heavily influence the decision to leave.

## 2. Predictive Intelligence Model (XGBoost)
To move from reactive to predictive analysis, we trained an advanced **XGBoost Classifier**.
* **Features Used:** Demographic data, account information, services signed up for (Tech Support, Streaming), and billing details.
* **Model Output:** A calibrated **Churn Probability (0% to 100%)** for each active customer.
* **Performance:** Evaluated rigorously on Precision, Recall, and ROC-AUC. High recall ensures we don't miss at-risk customers, while strong precision ensures marketing dollars are not wasted on unneeded retention offers.

## 3. Revenue Impact Calculation
Traditional churn metrics focus on headcount. This system prioritizes **Revenue at Risk**.
* **Formula:** `Revenue Loss = MonthlyCharges × 12 × Churn Probability`
* **Risk Bands:** Customers were segmented into Low (0–20%), Medium (20–50%), and High (50%+) risk bands based on their churn probability.
* By aggregating the Revenue Loss in the High and Medium risk bands, executives can instantly see the **Total Retention Opportunity Value**.

## 4. Automated Retention Strategy Engine
Instead of a one-size-fits-all approach, the platform dynamically tailors retention strategies based on the *reasons* a specific customer is likely to churn:
* **High Monthly Price Risk:** Triggers automated tier discount offers or bundling options to increase perceived value.
* **Short Tenure Risk:** Triggers immediate onboarding support, educational drip campaigns, and welcome calls.
* **Tech Support Deficit:** Recommends bundling premium tech support at a temporary discounted rate to prevent technical frustration.
* **Contract Vulnerability (Month-to-Month):** Recommends pitching a 1-year contract with an attractive 10-15% discount for locking in.

## 5. Power BI / Executive Tech Dashboard
To operationalize these insights, the intelligence platform provides a live Executive Dashboard (built here via Streamlit, easily exportable to Power BI).
**Key Metrics Monitored:**
* Total Customers & Active Base
* Churn Rate
* Total Revenue at Risk & High-Risk Count
* Retention Opportunity Value

**Visualizations included:**
1. Churn by Contract Type
2. Revenue at Risk by Segment (Pie Chart)
3. Tenure Distribution highlighting the high-risk un-tenured segment
4. Risk Heatmap of Churn Probability by Contract Type & Internet Service type.

---
**Consulting Notes:** 
The predictive capabilities of this platform represent an estimated 15-20% reduction in churn if the retention recommendations are actively integrated into CRM workflows (e.g., Salesforce, HubSpot). The focus on Revenue Impact over mere headcounts ensures maximum financial efficiency for the Customer Success team.
