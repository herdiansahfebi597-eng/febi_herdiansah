import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
# Mengimpor semua yang dibutuhkan dari keras secara langsung
import tensorflow as tf
from keras.models import Sequential
from keras.layers import Dense, Dropout
from keras.optimizers import Adam
from keras.callbacks import EarlyStopping
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

# --- 1. PRE-PROCESSING DATA ---
df = pd.read_csv("processed_kelulusan.csv")
X = df.drop("Lulus", axis=1)
y = df["Lulus"]

sc = StandardScaler()
Xs = sc.fit_transform(X)

# --- 2. PEMBAGIAN DATA ---
# PERBAIKAN: Menghapus 'stratify' pada train_test_split
# Karena data target (y) kemungkinan memiliki kelas dengan hanya 1 sampel,
# penggunaan 'stratify' akan menyebabkan ValueError.

# Split 1: Pisahkan menjadi Train (70%) dan Temp (30%)
X_train, X_temp, y_train, y_temp = train_test_split(
    Xs, y, test_size=0.3, random_state=42)

# Split 2: Bagi Temp (30%) menjadi Validation (15%) dan Test (15%)
# (0.5 dari 0.3 adalah 0.15)
# Kami juga menghilangkan 'stratify' di sini untuk menghindari error yang sama
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42)

print(X_train.shape, X_val.shape, X_test.shape)

# --- 3. PEMBANGUNAN MODEL ANN ---
# Menggunakan Sequential dari keras.models
model = Sequential([
    Dense(32, activation="relu", input_shape=(X_train.shape[1],)), # Input di definisikan langsung di layer pertama
    Dropout(0.3),
    Dense(16, activation="relu"),
    Dense(1, activation="sigmoid")  # Klasifikasi biner
])

# Menggunakan Adam dari keras.optimizers
model.compile(optimizer=Adam(1e-3),
              loss="binary_crossentropy",
              metrics=["accuracy","AUC"])
model.summary()

# --- 4. TRAINING MODEL ---
# Menggunakan EarlyStopping dari keras.callbacks
es = EarlyStopping(
    monitor="val_loss", patience=10, restore_best_weights=True
)

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=100, batch_size=32,
    callbacks=[es], verbose=1
)

# --- 5. EVALUASI MODEL ---
loss, acc, auc = model.evaluate(X_test, y_test, verbose=0)
print("\n--- Hasil Evaluasi ---")
print(f"Test Accuracy: {acc:.4f} | Test AUC: {auc:.4f}")

y_proba = model.predict(X_test).ravel()
y_pred = (y_proba >= 0.5).astype(int)

print("\n--- Confusion Matrix ---")
print(confusion_matrix(y_test, y_pred))
print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred, digits=3))

# --- 6. VISUALISASI ---
plt.figure(figsize=(8, 5))
plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Val Loss")
plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend()
plt.title("Learning Curve")
plt.tight_layout(); 
plt.savefig("learning_curve.png", dpi=120)
print("\nGrafik 'learning_curve.png' berhasil disimpan.")