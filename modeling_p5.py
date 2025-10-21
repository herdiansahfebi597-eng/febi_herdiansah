import pandas as pd
from sklearn.model_selection import train_test_split

# Muat data yang sudah diproses dari Pertemuan 4
df = pd.read_csv("processed_kelulusan.csv") #

# Pisahkan Fitur (X) dan Target (y)
X = df.drop('Lulus', axis=1) 
y = df['Lulus']

# Tahap 1: Train (70%) dan Temp (30%) - Stratify tetap di sini
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42) 

# Tahap 2: Validation (15%) dan Test (15%)
# HAPUS 'stratify=y_temp' untuk mengatasi error data kecil
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42) # <<< Hapus 'stratify=y_temp' di sini

# Cek ukuran akhir dataset
print(X_train.shape, X_val.shape, X_test.shape)
# --- Langkah 2: Baseline Model & Pipeline (Logistic Regression) ---
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, classification_report

num_cols = X_train.select_dtypes(include='number').columns

# 1. Buat Preprocessor Pipeline
pre = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy='median')),
                     ("sc", StandardScaler())]), num_cols)],
    remainder="drop")

# 2. Definisikan Model (Logistic Regression)
logreg = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)

# 3. Gabungkan Preprocessor dan Model
pipe_lr = Pipeline([("pre", pre), ("clf", logreg)])

# 4. Latih dan Prediksi
pipe_lr.fit(X_train, y_train)
y_val_pred = pipe_lr.predict(X_val)

# 5. Evaluasi Baseline
print("\n--- Evaluasi Baseline (Logistic Regression) ---")
print(f"F1 Score Baseline: {f1_score(y_val, y_val_pred, average='macro'):.3f}")
print(classification_report(y_val, y_val_pred, digits=3))
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline # Pastikan ini sudah diimpor di awal

# Catatan: Kita menggunakan 'pre' (preprocessor) yang sudah didefinisikan di Langkah 2

# 1. Definisikan Model Random Forest
rf = RandomForestClassifier(n_estimators=300, max_features='sqrt', class_weight='balanced', random_state=42)
pipe_rf = Pipeline([("pre", pre), ("clf", rf)]) # Gabungkan dengan preprocessor yang sama

# 2. Tuning Hyperparameter dengan Grid Search (Langkah 4)
# Definisikan parameter yang akan diuji
param = {"clf__max_depth": [None, 12, 20, 30], "clf__min_samples_split": [2, 5, 10]}

# Definisikan Cross-Validation
# *Penting:* Karena data sangat kecil, kita set n_splits=3 untuk menghindari error
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42) 

# Definisikan Grid Search
# Scoring menggunakan 'f1_macro' karena masalah ini adalah klasifikasi yang seimbang
gs_fit = GridSearchCV(
    pipe_rf, param_grid=param, cv=cv, scoring='f1_macro', n_jobs=-1, verbose=1
)

# 3. Latih Grid Search (Langkah Tuning)
print("\n--- Memulai Grid Search Tuning Random Forest... ---")
gs_fit.fit(X_train, y_train) 

# 4. Evaluasi Hasil Tuning Terbaik
best_rf = gs_fit.best_estimator_
y_val_best = best_rf.predict(X_val)

print("\n--- Hasil Tuning Terbaik (Random Forest) ---")
print(f"Best Params: {gs_fit.best_params_}")
print(f"Best CV F1 Score: {gs_fit.best_score_:.3f}")
print(f"RF F1 Score (Tuned) pada Validation Set: {f1_score(y_val, y_val_best, average='macro'):.3f}")

# Simpan model terbaik untuk evaluasi akhir
final_model = best_rf
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve, precision_recall_curve
import matplotlib.pyplot as plt

# 1. Pilih Model Final (Gunakan best_rf dari Langkah 4)
final_model = best_rf 

# 2. Prediksi menggunakan data TEST
y_test_pred = final_model.predict(X_test)

# 3. Evaluasi Metrik Klasifikasi
print("\n--- Evaluasi Akhir (TEST SET) ---")
print(f"F1 Score Final: {f1_score(y_test, y_test_pred, average='macro'):.3f}")
print(classification_report(y_test, y_test_pred, digits=3))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_test_pred))


# 4. ROC-AUC dan Plot ROC Curve
if hasattr(final_model, "predict_proba"):
    # Mendapatkan probabilitas kelas 1
    y_test_proba = final_model.predict_proba(X_test)[:, 1] 
    
    # Hitung ROC-AUC Score
    print(f"\nROC-AUC (test): {roc_auc_score(y_test, y_test_proba):.3f}")

    # Plot ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_test_proba)
    plt.figure()
    plt.plot(fpr, tpr, label='ROC (Test)')
    plt.title("ROC (Test)")
    plt.savefig("ROC_test.png", dpi=120) # Simpan plot
    plt.show() 
    import joblib

# Menyimpan model final terbaik ke disk
joblib.dump(final_model, "final_model.pkl") 
print("\nModel tersimpan ke 'final_model.pkl'.")