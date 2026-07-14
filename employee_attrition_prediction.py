"""
EMPLOYEE ATTRITION PREDICTION
------------------------------
A complete, beginner-to-intermediate friendly ML pipeline:
1. Load & explore data (EDA)
2. Clean & preprocess
3. Train multiple models
4. Evaluate & compare
5. Explain results (feature importance)

To use with a REAL dataset from your internship: just replace
'HR_Attrition.csv' below with their file, and make sure the target
column is named appropriately (rename it to 'Attrition' if different).
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # save plots to file instead of popping up a window
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, confusion_matrix,
                              classification_report, roc_curve)

sns.set_style('whitegrid')

# ----------------------------------------------------------------------
# 1. LOAD DATA
# ----------------------------------------------------------------------
df = pd.read_csv('HR_Attrition.csv')
print("Dataset shape:", df.shape)
print(df.head())
print("\nMissing values:\n", df.isnull().sum().sum(), "total missing cells")

# ----------------------------------------------------------------------
# 2. EDA — a few key visualizations
# ----------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(13, 10))

sns.countplot(x='Attrition', data=df, ax=axes[0, 0], palette='Set2')
axes[0, 0].set_title('Overall Attrition Count')

sns.countplot(x='OverTime', hue='Attrition', data=df, ax=axes[0, 1], palette='Set2')
axes[0, 1].set_title('Attrition by OverTime')

sns.boxplot(x='Attrition', y='MonthlyIncome', data=df, ax=axes[1, 0], palette='Set2')
axes[1, 0].set_title('Monthly Income vs Attrition')

sns.countplot(x='JobSatisfaction', hue='Attrition', data=df, ax=axes[1, 1], palette='Set2')
axes[1, 1].set_title('Attrition by Job Satisfaction (1=Low, 4=Very High)')

plt.tight_layout()
plt.savefig('eda_overview.png', dpi=150)
plt.close()
print("\nSaved eda_overview.png")

# ----------------------------------------------------------------------
# 3. PREPROCESSING
# ----------------------------------------------------------------------
data = df.copy()

# Encode target
data['Attrition'] = data['Attrition'].map({'Yes': 1, 'No': 0})

# Encode categorical features
cat_cols = data.select_dtypes(include='object').columns.tolist()
encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col])
    encoders[col] = le

X = data.drop('Attrition', axis=1)
y = data['Attrition']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ----------------------------------------------------------------------
# 4. TRAIN MULTIPLE MODELS
# ----------------------------------------------------------------------
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, class_weight='balanced'),
    'Decision Tree': DecisionTreeClassifier(max_depth=6, random_state=42, class_weight='balanced'),
    'Random Forest': RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42, class_weight='balanced'),
}

results = []
roc_data = {}

for name, model in models.items():
    if name == 'Logistic Regression':
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        y_proba = model.predict_proba(X_test_scaled)[:, 1]
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)

    results.append({'Model': name, 'Accuracy': acc, 'Precision': prec,
                     'Recall': rec, 'F1-Score': f1, 'ROC-AUC': auc})

    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_data[name] = (fpr, tpr, auc)

    print(f"\n===== {name} =====")
    print(classification_report(y_test, y_pred, target_names=['Stayed', 'Left']))

results_df = pd.DataFrame(results).sort_values('ROC-AUC', ascending=False)
print("\n\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))
results_df.to_csv('model_comparison.csv', index=False)

# ----------------------------------------------------------------------
# 5. ROC CURVE COMPARISON PLOT
# ----------------------------------------------------------------------
plt.figure(figsize=(7, 6))
for name, (fpr, tpr, auc) in roc_data.items():
    plt.plot(fpr, tpr, label=f'{name} (AUC={auc:.2f})')
plt.plot([0, 1], [0, 1], 'k--', alpha=0.4)
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve Comparison')
plt.legend()
plt.tight_layout()
plt.savefig('roc_comparison.png', dpi=150)
plt.close()
print("Saved roc_comparison.png")

# ----------------------------------------------------------------------
# 6. CONFUSION MATRIX for best model (Random Forest)
# ----------------------------------------------------------------------
best_model = models['Random Forest']
y_pred_best = best_model.predict(X_test)
cm = confusion_matrix(y_test, y_pred_best)

plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Stayed', 'Left'], yticklabels=['Stayed', 'Left'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix - Random Forest')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150)
plt.close()
print("Saved confusion_matrix.png")

# ----------------------------------------------------------------------
# 7. FEATURE IMPORTANCE (why do employees leave?)
# ----------------------------------------------------------------------
importances = pd.Series(best_model.feature_importances_, index=X.columns)
top_features = importances.sort_values(ascending=False).head(10)

plt.figure(figsize=(8, 6))
sns.barplot(x=top_features.values, y=top_features.index, palette='viridis')
plt.title('Top 10 Features Driving Attrition (Random Forest)')
plt.xlabel('Importance')
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=150)
plt.close()
print("Saved feature_importance.png")

print("\nTop drivers of attrition:")
print(top_features.to_string())

print("\nAll done. Files generated: eda_overview.png, roc_comparison.png, "
      "confusion_matrix.png, feature_importance.png, model_comparison.csv")
