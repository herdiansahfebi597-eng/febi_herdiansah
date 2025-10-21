import pandas as pd
df = pd.read_csv("kelulusan_mahasiswa.csv")
print(df.info())
print(df.head())
print(df.isnull().sum()) # Cek Missing Value

df = df.drop_duplicates() # Hapus Duplikat

import seaborn as sns # Import Seaborn
import matplotlib.pyplot as plt # Import Matplotlib
sns.boxplot(x=df['IPK']) # Buat Boxplot
plt.title('Boxplot IPK') 
plt.show()
# 1. Hitung Statistik Deskriptif
print("\n--- Statistik Deskriptif ---")
print(df.describe())

# 2. Buat Histogram Distribusi IPK
print("\n--- Visualisasi: Histogram IPK ---")
import matplotlib.pyplot as plt # Pastikan ini sudah diimpor, jika belum
sns.histplot(df['IPK'], bins=10, kde=True)
plt.title('Distribusi IPK') # Tambahan agar ada judul
plt.show()

# 3. Visualisasi Scatterplot (IPK vs Waktu Belajar)
print("\n--- Visualisasi: Scatterplot ---")
# Catatan: Pastikan nama kolom target ('Lulus' atau 'Lulus') sesuai dengan data Anda. 
# Saya gunakan 'lulus' sesuai file CSV awal.
sns.scatterplot(x='IPK', y='Waktu_Belajar_Jam', data=df, hue='Lulus') 
plt.title('Hubungan IPK vs Waktu Belajar')
plt.show()

# 4. Tampilkan Heatmap Korelasi
print("\n--- Visualisasi: Heatmap Korelasi ---")
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title('Heatmap Korelasi Antar Variabel')
plt.show()
# 1. Membuat Fitur Baru
# df['Rasio_Absensi']: Menghitung rasio kehadiran (asumsi 14 total pertemuan)
df['Rasio_Absensi'] = df['Jumlah_Absensi'] / 14 

# df['IPK_x_Study']: Membuat fitur interaksi antara IPK dan Jam Belajar
df['IPK_x_Study'] = df['IPK'] * df['Waktu_Belajar_Jam']

# 2. Menyimpan Dataset yang Sudah Diproses
# Menyimpan DataFrame yang sudah dimodifikasi ke file baru
df.to_csv("processed_kelulusan.csv", index=False)
print("\nLangkah 5 Selesai: Fitur baru berhasil dibuat dan data disimpan ke 'processed_kelulusan.csv'.")
from sklearn.model_selection import train_test_split

# 1. Pisahkan Fitur (X) dan Target (y)
# Catatan: Kita menggunakan 'Lulus' (L besar) sesuai koreksi sebelumnya.
X = df.drop('Lulus', axis=1) 
y = df['Lulus']

# 2. Lakukan HANYA SATU KALI pembagian (Train 85%, Test 15%)
# Kita menghilangkan set Validasi karena data terlalu kecil.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.15, stratify=y, random_state=42) 

# 3. Verifikasi Hasil Pembagian
print("\nLangkah 6 Selesai: Verifikasi Ukuran Dataset (Train 85%, Test 15%)")
print(f"Set Train: {X_train.shape}")
print(f"Set Test: {X_test.shape}")

# Catatan: Anda sekarang hanya memiliki X_train, y_train, X_test, dan y_test.