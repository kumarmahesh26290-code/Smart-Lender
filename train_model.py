import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score

# ==========================
# Load Dataset
# ==========================
df = pd.read_csv("dataset/Smart_Lender_Synthetic_Dataset_500_Records.csv")

print("Dataset Loaded Successfully!")
print(df.head())

# ==========================
# Encode Categorical Columns
# ==========================

categorical_columns = [
    "Gender",
    "Married",
    "Education",
    "Self_Employed",
    "Property_Area",
    "Loan_Status"
]

encoders = {}

for col in categorical_columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

# Save Encoders
joblib.dump(encoders, "encoders.pkl")

print("Encoders Saved Successfully!")

# ==========================
# Features & Target
# ==========================

X = df.drop("Loan_Status", axis=1)
y = df["Loan_Status"]

# ==========================
# Train Test Split
# ==========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# ==========================
# Models
# ==========================

models = {
    "Decision Tree": DecisionTreeClassifier(random_state=42),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ),

    "KNN": KNeighborsClassifier(),

    "XGBoost": XGBClassifier(
        eval_metric="logloss",
        random_state=42
    )
}

best_model = None
best_accuracy = 0

print("\n===============================")
print("MODEL ACCURACY")
print("===============================")

for name, model in models.items():

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    print(f"{name} : {accuracy*100:.2f}%")

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model

# ==========================
# Save Best Model
# ==========================

joblib.dump(best_model, "model.pkl")

print("\n===============================")
print("Best Model Saved Successfully!")
print(f"Best Accuracy : {best_accuracy*100:.2f}%")
print("===============================")