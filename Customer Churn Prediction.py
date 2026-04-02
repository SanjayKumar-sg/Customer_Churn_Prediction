import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score

# Load dataset
data = pd.read_csv("customer_churn.csv")

print(data.head())

# Handle missing values
data = data.dropna()

# Encode categorical variables
le = LabelEncoder()
for column in data.select_dtypes(include=['object']).columns:
    data[column] = le.fit_transform(data[column])

# Features and target
X = data.drop("Churn", axis=1)
y = data["Churn"]

# Train test split
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42)

# Logistic Regression
lr = LogisticRegression()
lr.fit(X_train,y_train)
y_pred_lr = lr.predict(X_test)

# Random Forest
rf = RandomForestClassifier()
rf.fit(X_train,y_train)
y_pred_rf = rf.predict(X_test)

print("Logistic Regression Accuracy:", accuracy_score(y_test,y_pred_lr))
print("Random Forest Accuracy:", accuracy_score(y_test,y_pred_rf))

print(classification_report(y_test,y_pred_rf))

roc = roc_auc_score(y_test, rf.predict_proba(X_test)[:,1])
print("ROC AUC Score:", roc)