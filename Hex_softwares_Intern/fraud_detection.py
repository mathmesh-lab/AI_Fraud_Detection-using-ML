import pandas as pd
import logging
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.ensemble import RandomForestClassifier
from lightgbm import LGBMClassifier
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
import joblib
import os

# ============ Setup Logging to File + Console ============
LOG_FILE = "fraud_detection.log"
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler()
    ]
)

# ============ Load dataset ============
logging.info("📥 Loading dataset...")
file_path = "Fraudulent_E-Commerce_Transaction_Data_2.csv"

if not os.path.exists(file_path):
    logging.error(f"❌ File not found: {file_path}")
    exit()

df = pd.read_csv(file_path)
df.columns = df.columns.str.strip()
logging.info(f"✅ Dataset loaded successfully.")
logging.info(f"📊 Columns: {list(df.columns)}")

# ============ Feature Engineering ============
if 'Transaction Date' in df.columns:
    df['Transaction Date'] = pd.to_datetime(df['Transaction Date'], errors='coerce')
    df['Transaction Hour'] = df['Transaction Date'].dt.hour
    df['Is_Night'] = df['Transaction Hour'].apply(lambda x: 1 if x < 6 or x > 22 else 0)
    logging.info("🕒 Time features added: Transaction Hour, Is_Night")
else:
    logging.warning("⚠️ 'Transaction Date' column not found. Skipping time features.")

# ============ Plots ============
try:
    sns.countplot(data=df, x="Is Fraudulent")
    plt.title("Fraudulent vs Non-Fraudulent Transactions")
    plt.savefig("fraud_vs_nonfraud.png")
    plt.clf()
    logging.info("📈 Saved: fraud_vs_nonfraud.png")

    sns.countplot(data=df, x="Payment Method", hue="Is Fraudulent")
    plt.title("Payment Method Distribution (Fraud/Not Fraud)")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig("payment_method_fraud.png")
    plt.clf()
    logging.info("📈 Saved: payment_method_fraud.png")
except Exception as e:
    logging.warning(f"⚠️ Plotting failed: {e}")

# ============ Feature Selection ============
features = ['Transaction Amount', 'Quantity', 'Customer Age', 'Account Age Days', 'Transaction Hour',
            'Is_Night', 'Payment Method', 'Product Category', 'Device Used']

X = df[features]
y = df['Is Fraudulent']

# ============ Preprocessing ============
X = pd.get_dummies(X)
scaler = StandardScaler()
X[X.columns] = scaler.fit_transform(X)
logging.info(f"✅ Feature encoding and scaling completed. Final shape: {X.shape}")

# ============ Split Data ============
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
logging.info("📊 Train-test split completed.")

# ============ Handle Imbalance ============
smote = SMOTE(random_state=42)
X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)
logging.info(f"🔁 SMOTE resampling done. New training size: {X_train_bal.shape}")

# ============ Train Models ============
models = {
    "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42),
    "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
    "LightGBM": LGBMClassifier(random_state=42)
}

for name, model in models.items():
    logging.info(f"🚀 Training {name}...")
    model.fit(X_train_bal, y_train_bal)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    # Logging reports
    report = classification_report(y_test, y_pred, output_dict=False)
    roc_score = roc_auc_score(y_test, y_proba)
    logging.info(f"\n{name} Report:\n{report}")
    logging.info(f"{name} ROC-AUC Score: {roc_score:.4f}")

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f"{name} Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(f"{name.lower()}_confusion_matrix.png")
    plt.clf()
    logging.info(f"📊 Saved: {name.lower()}_confusion_matrix.png")

    # ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    plt.plot(fpr, tpr, label=f"{name} (AUC={roc_score:.2f})")

# ============ Combined ROC Curve ============
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.tight_layout()
plt.savefig("roc_comparison.png")
plt.clf()
logging.info("📊 Saved: roc_comparison.png")

# ============ Save Model ============
joblib.dump(models["XGBoost"], "fraud_model_xgb.joblib")
logging.info("💾 Saved model: fraud_model_xgb.joblib")

logging.info("✅ Pipeline execution complete.")
