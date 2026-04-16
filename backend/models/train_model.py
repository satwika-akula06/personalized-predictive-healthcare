import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import LabelEncoder, StandardScaler

# Models
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier

# -------------------------------
# 1. Load Dataset
# -------------------------------
print("Loading dataset...")

df = pd.read_csv('data/dataset.csv')

print("Dataset Loaded Successfully!\n")
print(df.head())

# Keep top diseases
df = df.dropna()

# -------------------------------
# 2. Data Preparation
# -------------------------------
print("\nPreparing data...")

# Encode Gender
df['gender'] = df['gender'].map({'Male': 0, 'Female': 1})

# Features & Target
X = df.drop('prognosis', axis=1)

le = LabelEncoder()
y = le.fit_transform(df['prognosis'])

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Data split completed!")

# (Class Weights)
from sklearn.utils.class_weight import compute_class_weight
import numpy as np

classes = np.unique(y_train)
weights = compute_class_weight(class_weight='balanced', classes=classes, y=y_train)

class_weights = dict(zip(classes, weights))

# -------------------------------
# 3. Scaling (CORRECT POSITION)
# -------------------------------
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# -------------------------------
# 4. Initialize Models
# -------------------------------
print("\nInitializing models...")

models = {
    "Decision Tree": DecisionTreeClassifier(max_depth=20, class_weight='balanced'),
    "Random Forest": RandomForestClassifier(n_estimators=700,max_depth=None,min_samples_split=2,min_samples_leaf=1,max_features='sqrt'),
    "Naive Bayes": GaussianNB(),
    "Logistic Regression": LogisticRegression(max_iter=3000, class_weight='balanced'),
    "SVM": SVC(kernel='rbf', C=3, probability=True, class_weight='balanced'),
    "KNN": KNeighborsClassifier(n_neighbors=9),
    "XGBoost": XGBClassifier(n_estimators=700,max_depth=12,learning_rate=0.03,subsample=0.9,colsample_bytree=0.9,eval_metric='mlogloss')
}

# -------------------------------
# 5. Train Models
# -------------------------------
print("\nTraining models...\n")

accuracies = {}

for name, model in models.items():
    
    if name in ["Logistic Regression", "SVM", "KNN"]:
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    accuracies[name] = acc
    
    print(f"{name} Accuracy: {acc:.4f}")

# -------------------------------
# 6. Ensemble (BEST VERSION)
# -------------------------------
print("\nCreating Ensemble Model...")

ensemble_model = VotingClassifier(
    estimators=[
        ("rf", models["Random Forest"]),
        ("lr", models["Logistic Regression"]),
        ("svm", models["SVM"]),
        ("xgb", models["XGBoost"])
    ],
    voting='soft',
    weights=[5, 2, 4, 6]
)

ensemble_model.fit(X_train_scaled, y_train)
y_pred_ensemble = ensemble_model.predict(X_test_scaled)
ensemble_acc = accuracy_score(y_test, y_pred_ensemble)

print(f"\nEnsemble Accuracy: {ensemble_acc:.4f}")

# -------------------------------
# 7. Visualization
# -------------------------------
accuracies["Ensemble"] = ensemble_acc

plt.figure(figsize=(10, 5))
plt.bar(accuracies.keys(), accuracies.values())
plt.xticks(rotation=45)
plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy")
plt.tight_layout()
plt.show()

# -------------------------------
# 8. Confusion Matrix
# -------------------------------
cm = confusion_matrix(y_test, y_pred_ensemble)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, cmap="Blues", xticklabels=le.classes_, yticklabels=le.classes_)
plt.title("Confusion Matrix - Ensemble Model")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# -------------------------------
# 9. Report
# -------------------------------
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred_ensemble))

# -------------------------------
# 10. Save Model
# -------------------------------
joblib.dump(ensemble_model, 'models/model.pkl')
joblib.dump(le, 'models/label_encoder.pkl')
joblib.dump(scaler, 'models/scaler.pkl')
joblib.dump(list(X.columns), 'models/feature_names.pkl')

print("\nModel saved successfully!")