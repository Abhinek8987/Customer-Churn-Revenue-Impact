import app
from flask import Flask, session
import pandas as pd
import numpy as np

# Create identical context format for the generation payload
with app.app.test_request_context('/generate-summary'):
    df = pd.DataFrame({
        'CustomerID': ['CUST-1', 'CUST-2', 'CUST-3', 'CUST-4', 'CUST-5', 'CUST-6', 'CUST-7', 'CUST-8', 'CUST-9', 'CUST-10'],
        'Churn': ['Yes']*10,
        'Risk_Level': ['High']*10,
        'Revenue_at_Risk': [1000, 2000, 3000, 4000, 5000, 1500, 2500, 3500, 4500, 5500],
        'Churn_Probability': [0.95, 0.94, 0.93, 0.92, 0.91, 0.90, 0.89, 0.88, 0.87, 0.86],
        'Top_Risk_Factors': ['A']*10,
        'Contract': ['Month-to-month']*10
    })
    
    app.PROCESSED_DATA_STORE['test_id'] = {
        'df': df,
        'metrics': {'roc_auc': 0.95, 'precision': 0.9, 'recall': 0.9, 'f1': 0.9}
    }
    session['data_id'] = 'test_id'
    
    # Run the generator function
    response = app.generate_summary()
    
    # Save direct to disk
    with open('test_output.pdf', 'wb') as f:
        f.write(response.get_data())
        
    print("PDF Successfully written to test_output.pdf")
