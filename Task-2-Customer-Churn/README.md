# Task 2: Customer churn pipeline

Predicts which customers of a phone and internet company will leave. The cleaning of the columns and the model are saved together in one file.

## Results

Both models were tuned with the same 5-fold cross-validation on 5,625 customers and then tested on 1,407 others.

| Model | Cross-validation accuracy | Test accuracy | Leavers found | AUC |
| :--- | ---: | ---: | ---: | ---: |
| Always "will stay" | 73.4% | 73.4% | 0% | 0.50 |
| Logistic Regression (saved) | 80.7% | 78.8% | 52% | 0.83 |
| Random Forest | 80.4% | 79.6% | 49% | 0.83 |

- The two models are nearly equal. Logistic Regression is saved because it did slightly better in cross-validation.
- The model misses about half of the customers who leave.
- How long someone has been a customer matters most, followed by the internet service and the monthly charges.

## Use the saved model

```bash
pip install -r requirements.txt
```

```python
import joblib
import pandas as pd

model = joblib.load("churn_pipeline_model.joblib")
customer = pd.DataFrame([{
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
    "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
    "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 70.7, "TotalCharges": 151.65,
}])
print(f"Chance of leaving: {model.predict_proba(customer)[0, 1]:.0%}")
```

The file needs scikit-learn 1.8.0, the version in `requirements.txt`.

## Files

- `Task2_Customer_Churn_Pipeline.ipynb`: the full notebook. It downloads the Telco Customer Churn data itself.
- `churn_pipeline_model.joblib`: the saved pipeline.
