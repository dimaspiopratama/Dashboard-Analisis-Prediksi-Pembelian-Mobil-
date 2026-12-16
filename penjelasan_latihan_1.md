# Penjelasan Kasus - latihan_1.ipynb

## Ringkasan Kasus

Kasus pada notebook ini adalah **prediksi nilai pembelian mobil (`car purchase amount`)** berdasarkan karakteristik pelanggan (masalah regresi) menggunakan dataset `car_purchasing.csv`.

Fitur yang dipakai untuk prediksi: `age`, `annual Salary`, `credit card debt`, `net worth`.

---

## Penjelasan per Syntax / Cell

### Cell 0

**Penjelasan:** Import library untuk manipulasi data (pandas, numpy) dan visualisasi (matplotlib, seaborn).

```python
import pandas as pd 
import numpy as np 
import matplotlib.pyplot as plt
import seaborn as sns
```

### Cell 1

**Penjelasan:** Membaca dataset `car_purchasing.csv` (encoding latin-1) ke DataFrame `df`.

```python
df = pd.read_csv('car_purchasing.csv',encoding='latin-1')
```

### Cell 2

**Penjelasan:** Menampilkan isi DataFrame untuk melihat sekilas data.

```python
df
```

### Cell 3

**Penjelasan:** Melihat struktur data: jumlah baris/kolom, tipe data, dan nilai non-null.

```python
df.info()
```

### Cell 4

**Penjelasan:** Mengecek jumlah missing value pada tiap kolom.

```python
df.isna().sum()
```

### Cell 5

**Penjelasan:** Mengecek jumlah baris duplikat.

```python
df.duplicated().sum()
```

### Cell 6

**Penjelasan:** Statistik deskriptif kolom numerik (mean, std, min, max, quartil).

```python
df.describe()
```

### Cell 7

**Penjelasan:** Statistik deskriptif untuk kolom bertipe objek/kategori (count, unique, top, freq).

```python
df.describe(include='object')
```

### Cell 8

**Penjelasan:** Menghitung matriks korelasi antar fitur numerik utama.

```python
df[['age','annual Salary','credit card debt','net worth','car purchase amount']].corr()
```

### Cell 9

**Penjelasan:** Melihat korelasi tiap fitur numerik terhadap target `car purchase amount` (diurutkan). Terlihat age, annual Salary, net worth paling berkorelasi positif kuat.

```python
df[['age','annual Salary','credit card debt','net worth','car purchase amount']].corr()['car purchase amount'].sort_values(ascending=False)
```

### Cell 10

**Penjelasan:** Visualisasi scatter plot hubungan `age` dengan `car purchase amount`.

```python
plt.scatter(df['age'],df['car purchase amount'],alpha=0.5)
plt.title('Number of car purchases and age')
plt.xlabel('Age')
plt.ylabel('Car Purchase Amount')
plt.show()
```

### Cell 11

**Penjelasan:** Melihat distribusi jumlah data per negara.

```python
df['country'].value_counts()
```

### Cell 12

**Penjelasan:** Memfilter dan menampilkan baris dengan negara Bolivia (pengecekan data).

```python
df[df['country'] == 'Bolivia']
```

### Cell 13

**Penjelasan:** Mencari baris yang negaranya mengandung "Israel" (case-insensitive) untuk diperiksa sebelum dibuang.

```python
df[df['country'].str.contains('Israel', case=False, na=False)]
```

### Cell 14

**Penjelasan:** Pembersihan data: menghapus spasi pada kolom `country`, lalu membuang baris dengan negara Israel.

```python
df['country'] = df['country'].str.strip()
df = df[df['country'].str.lower() != 'israel']
```

### Cell 15

**Penjelasan:** Melihat distribusi jumlah data per negara setelah pembersihan.

```python
df['country'].value_counts()
```

### Cell 16

**Penjelasan:** Menampilkan daftar nama kolom untuk memastikan nama kolom yang dipakai.

```python
df.columns.tolist()
```

### Cell 17

**Penjelasan:** Membuat kolom baru `Gender` dari kolom `gender` (1 = Female, selain itu Male) agar lebih mudah dibaca.

```python
df['Gender'] = df['gender'].apply(lambda x: 'Female' if x == 1 else 'Male')
```

### Cell 18

**Penjelasan:** Menampilkan isi DataFrame untuk melihat sekilas data.

```python
df
```

### Cell 19

**Penjelasan:** Menghitung jumlah pelanggan Female dan Male.

```python
df['Gender'].value_counts()
```

### Cell 20

**Penjelasan:** Mengambil usia minimum pelanggan per Gender.

```python
gen = df.groupby('Gender')['age'].min()
gen
```

### Cell 21

**Penjelasan:** Visualisasi pie chart proporsi usia minimum per Gender.

```python
df.groupby('Gender')['age'].min().plot(kind='pie',autopct='%1.1f%%')
plt.title('Gender berdasarkan umur')
plt.ylabel('')
plt.show()
```

### Cell 22

**Penjelasan:** Menghitung rata-rata gaji tahunan per Gender (diurutkan menurun).

```python
df.groupby('Gender')['annual Salary'].mean().sort_values(ascending=False)
```

### Cell 23

**Penjelasan:** Menghitung rata-rata kekayaan bersih (net worth) per Gender.

```python
df.groupby('Gender')['net worth'].mean().sort_values(ascending=False)
```

### Cell 24

**Penjelasan:** Melihat usia maksimum pada data (untuk acuan pembuatan kelompok usia).

```python
df['age'].max()
```

### Cell 25

**Penjelasan:** Mendefinisikan fungsi `age_group` untuk mengelompokkan usia ke rentang 20-30, 30-40, 40-50, 50-60, 60+.

```python
def age_group(row):
    if row['age'] < 30:
        return '20-30'
    elif row['age'] < 40:
        return '30-40'
    elif row['age'] < 50:
        return '40-50'
    elif row['age'] < 60:
        return '50-60'
    else:
        return '60+'
```

### Cell 26

**Penjelasan:** Menerapkan fungsi `age_group` untuk membuat kolom baru `age_range`.

```python
df['age_range'] = df.apply(age_group,axis=1)
```

### Cell 27

**Penjelasan:** Menampilkan isi DataFrame untuk melihat sekilas data.

```python
df
```

### Cell 28

**Penjelasan:** Melihat jumlah pelanggan pada tiap kelompok usia.

```python
df['age_range'].value_counts()
```

### Cell 29

**Penjelasan:** Menampilkan histogram distribusi usia pelanggan.

```python
plt.hist(df['age'],edgecolor='black')
plt.xlabel('age')
plt.ylabel('Frequency')
plt.title('Histogram Age')
plt.show()
```

### Cell 30

**Penjelasan:** Rata-rata gaji tahunan per kelompok usia.

```python
df.groupby('age_range')['annual Salary'].mean().sort_values(ascending=False)
```

### Cell 31

**Penjelasan:** Nilai pembelian mobil maksimum per kelompok usia.

```python
df.groupby('age_range')['car purchase amount'].max().sort_values(ascending=False)
```

### Cell 32

**Penjelasan:** Rata-rata gaji tahunan berdasarkan kombinasi Gender dan kelompok usia.

```python
df.groupby(['Gender','age_range'])['annual Salary'].mean().sort_values(ascending=False)
```

### Cell 33

**Penjelasan:** Menentukan target (y): car purchase amount yang akan diprediksi.

```python
X = df[['age','annual Salary','credit card debt','net worth']]
y = df['car purchase amount']
```

### Cell 34

**Penjelasan:** Import fungsi untuk membagi data latih dan uji.

```python
from sklearn.model_selection import train_test_split
```

### Cell 35

**Penjelasan:** Membagi data menjadi 80% training dan 20% testing.

```python
X_train,X_test,y_train,y_test = train_test_split(X,y, test_size=0.2)
```

### Cell 36

**Penjelasan:** Menampilkan jumlah data training dan testing.

```python
print(f'Training : {len(X_train)}')
print(f'Testing  : {len(X_test)}')
```

### Cell 37

**Penjelasan:** Import StandardScaler untuk standarisasi fitur (mean=0, std=1).

```python
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
```

### Cell 38

**Penjelasan:** Fit scaler pada data train lalu transform X_train dan X_test (mencegah data leakage).

```python
X_train_scaler = scaler.fit_transform(X_train)
X_test_scaler  = scaler.transform(X_test)
```

### Cell 39

**Penjelasan:** Mendefinisikan fungsi evaluasi `model()` untuk mencetak MAE, MSE, RMSE, dan R2.

```python
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
def model(prediksi):
    print(f'Mae : {mean_absolute_error(y_test,prediksi)}')
    print(f'Mse : {mean_squared_error(y_test,prediksi)}')
    print('RMSE : ',np.sqrt(mean_squared_error(y_test,prediksi)))
    print('R2 : ',r2_score(y_test,prediksi))
```

### Cell 40

**Penjelasan:** Import model Linear Regression.

```python
from sklearn.linear_model import LinearRegression
```

### Cell 41

**Penjelasan:** Membuat objek model Linear Regression.

```python
linear = LinearRegression()
```

### Cell 42

**Penjelasan:** Melatih Linear Regression pada data training yang sudah diskalakan.

```python
linear.fit(X_train_scaler,y_train)
```

### Cell 43

**Penjelasan:** Memprediksi nilai pembelian mobil pada data test dengan Linear Regression.

```python
linear_prediksi = linear.predict(X_test_scaler)
linear_prediksi
```

### Cell 44

**Penjelasan:** Mengevaluasi performa Linear Regression (MAE, MSE, RMSE, R2).

```python
model(linear_prediksi)
```

### Cell 45

**Penjelasan:** Menampilkan koefisien tiap fitur dari model Linear Regression.

```python
linear.coef_
```

### Cell 46

**Penjelasan:** Import model Support Vector Regressor (SVR).

```python
from sklearn.svm import SVR
```

### Cell 47

**Penjelasan:** Membuat objek model SVR.

```python
model_svr = SVR()
```

### Cell 48

**Penjelasan:** Melatih SVR pada data training.

```python
model_svr.fit(X_train_scaler,y_train)
```

### Cell 49

**Penjelasan:** Menentukan kandidat hyperparameter SVR (C, kernel, degree) untuk tuning.

```python
param_grid_svr = {'C':[0.01,0.1,0.5], 'kernel': ['linear','rbf','poly'],'degree':[2,3,4]}
```

### Cell 50

**Penjelasan:** Menentukan kandidat hyperparameter SVR (C, kernel, degree) untuk tuning.

```python
from sklearn.model_selection import GridSearchCV
grid_svr = GridSearchCV(model_svr,param_grid_svr,cv=5)
```

### Cell 51

**Penjelasan:** Menjalankan tuning SVR (mencoba kombinasi parameter dengan cross-validation).

```python
grid_svr.fit(X_train_scaler,y_train)
```

### Cell 52

**Penjelasan:** Memprediksi data test menggunakan SVR terbaik hasil tuning.

```python
prediksi_svr = grid_svr.predict(X_test_scaler)
```

### Cell 53

**Penjelasan:** Mengevaluasi performa SVR hasil tuning.

```python
model(prediksi_svr)
```

### Cell 54

**Penjelasan:** Menampilkan parameter terbaik SVR hasil GridSearchCV.

```python
grid_svr.best_params_
```

### Cell 55

**Penjelasan:** Import model Random Forest Regressor.

```python
from sklearn.ensemble import RandomForestRegressor
```

### Cell 56

**Penjelasan:** Membuat objek Random Forest Regressor.

```python
rfr_model = RandomForestRegressor()
```

### Cell 57

**Penjelasan:** Menentukan kandidat hyperparameter Random Forest (n_estimators, max_depth).

```python
param_grid_rfr = {'n_estimators': [11,12,10,13,14,15,16,17],'max_depth':[8,9,10,11,12]}
```

### Cell 58

**Penjelasan:** Menentukan kandidat hyperparameter Random Forest (n_estimators, max_depth).

```python
grid_rfr = GridSearchCV(rfr_model,param_grid_rfr)
```

### Cell 59

**Penjelasan:** Meratakan target y ke bentuk 1D (format yang umum dipakai sklearn).

```python
y.values.ravel()
```

### Cell 60

**Penjelasan:** Menjalankan tuning/training Random Forest dengan GridSearchCV.

```python
grid_rfr.fit(X_train_scaler,y_train.values.ravel())
```

### Cell 61

**Penjelasan:** Memprediksi data test menggunakan Random Forest terbaik.

```python
prediksi_rfr = grid_rfr.predict(X_test_scaler)
```

### Cell 62

**Penjelasan:** Mengevaluasi performa Random Forest hasil tuning.

```python
model(prediksi_rfr)
```

### Cell 63

**Penjelasan:** Menampilkan parameter terbaik Random Forest.

```python
grid_rfr.best_params_
```

### Cell 64

**Penjelasan:** Import joblib untuk menyimpan model/objek.

```python
import joblib
joblib.dump(grid_rfr,'model_rfr.pkl')
```

### Cell 65

**Penjelasan:** Menyimpan scaler ke file `Scaler.pkl` agar preprocessing konsisten saat dipakai di aplikasi (`app.py`).

```python
joblib.dump(scaler,'Scaler.pkl')
```

---

## Kesimpulan

Notebook ini membangun model regresi untuk memprediksi `car purchase amount`. Dari beberapa model yang dicoba (Linear Regression, SVR, Random Forest dengan tuning), model Random Forest terbaik disimpan sebagai `model_rfr.pkl` bersama `Scaler.pkl` untuk digunakan pada aplikasi prediksi.
