import joblib
import pandas as pd
import numpy as np # Tambahkan ini untuk pembulatan

# Load model
model = joblib.load("final_model.pkl")

# Contoh input data manual (harus pakai DataFrame, kolom sama persis dengan training)
# Kita harus menghitung Rasio_Absensi dan IPK_x_Study di sini!

# Angka sampel asli Anda: IPK=3.5, Jumlah_Absensi=80, Waktu_Belajar_Jam=2.
# Asumsi 80 adalah salah ketik dan seharusnya 8 (8/14) agar mirip data Anda.
ipk_val = 3.5
absensi_val = 8
waktu_val = 2

sample_data = pd.DataFrame([{
    "IPK": ipk_val,
    "Jumlah_Absensi": absensi_val,
    "Waktu_Belajar_Jam": waktu_val,
    # <<< Tambahkan Fitur Engineering hasil kalkulasi: >>>
    "Rasio_Absensi": absensi_val / 14, 
    "IPK_x_Study": ipk_val * waktu_val
}])

# Prediksi
pred = model.predict(sample_data)
# Jika model mendukung, ambil probabilitas
if hasattr(model, "predict_proba"):
    proba = model.predict_proba(sample_data)[:, 1][0]
    print(f"Hasil prediksi untuk data sample: {pred[0]} (Probabilitas Lulus: {proba:.3f})")
else:
    print("Hasil prediksi untuk data sample:", pred)


# --- Prediksi dataset baru (bagian ini sudah benar) ---
df_new = pd.read_csv("processed_kelulusan.csv")
X_new = df_new.drop("Lulus", axis=1)

y_pred_all = model.predict(X_new)
print("Prediksi untuk semua data (10 pertama):", y_pred_all[:10])