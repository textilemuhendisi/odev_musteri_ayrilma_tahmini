"""
Türkiye Yapay Zeka Akademisi - Makine Öğrenmesi Ara Ödev
Konu: Müşteri Ayrılma (Churn) Tahmini ile Temel Makine Öğrenmesi Akışı

Amaç:
    400 satırlık sentetik müşteri verisi üzerinde veri inceleme, eksik değer
    doldurma, yeni öznitelik üretimi, One-Hot Encoding, ölçekleme,
    train/validation/test ayrımı, çoklu model eğitimi (Logistic Regression, KNN
    ve bonus Decision Tree), validation ile model seçimi ve test seti
    değerlendirme adımlarını uçtan uca uygulamaktır.

Kullanılan Kütüphaneler:
    - numpy
    - pandas
    - scikit-learn

Çalıştırma Adımları:
    1. Sanal ortam oluşturun ve aktif edin:
       python -m venv venv
       .\\venv\\Scripts\\activate   (Windows PowerShell)
    2. Gerekli paketleri kurun:
       pip install -r requirements.txt
    3. Betiği çalıştırın:
       python musteri_ayrilma_tahmini.py
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# 2. Veri setinin hazırlanması (pandas DataFrame, 400 satır)
rng = np.random.default_rng(42)
n_samples = 400

sehirler = rng.choice(
    ["İstanbul", "Ankara", "İzmir", "Bursa", "Antalya"],
    size=n_samples,
    p=[0.35, 0.22, 0.18, 0.13, 0.12],
)
uyelik_tipleri = rng.choice(
    ["Basic", "Standard", "Premium"],
    size=n_samples,
    p=[0.45, 0.35, 0.20],
)
yas = rng.integers(18, 66, size=n_samples)
abonelik_suresi = rng.integers(1, 49, size=n_samples)  # ay cinsinden
destek_talebi_sayisi = rng.poisson(lam=2.0, size=n_samples)

uyelik_gelir_ek = np.where(
    uyelik_tipleri == "Premium",
    18000,
    np.where(uyelik_tipleri == "Standard", 7000, 0),
)
gelir = np.round(
    np.clip(
        22000 + yas * 320 + uyelik_gelir_ek + rng.normal(0, 8000, size=n_samples),
        17000,
        120000,
    ),
    -2,
)

# Kısa abonelik, yüksek destek talebi ve Basic paket ayrılma olasılığını artırır
logit = (
    -0.6
    - 0.09 * abonelik_suresi
    + 0.95 * destek_talebi_sayisi
    + np.where(
        uyelik_tipleri == "Basic",
        1.2,
        np.where(uyelik_tipleri == "Standard", 0.1, -1.1),
    )
    - 0.00003 * (gelir - 35000)
    + np.where(sehirler == "İstanbul", 0.35, 0.0)
    + rng.normal(0, 0.55, size=n_samples)
)
churn_olasilik = 1 / (1 + np.exp(-logit))
churn = (rng.random(n_samples) < churn_olasilik).astype(int)

df = pd.DataFrame(
    {
        "yas": yas.astype(float),
        "gelir": gelir.astype(float),
        "abonelik_suresi": abonelik_suresi,
        "destek_talebi_sayisi": destek_talebi_sayisi,
        "sehir": sehirler,
        "uyelik_tipi": uyelik_tipleri,
        "churn": churn,
    }
)

# Eksik değer işleme adımını pratik etmek için kontrollü NaN ekleme
df.loc[rng.choice(df.index, size=8, replace=False), "yas"] = np.nan
df.loc[rng.choice(df.index, size=10, replace=False), "gelir"] = np.nan
df.loc[rng.choice(df.index, size=6, replace=False), "sehir"] = np.nan

# 3. İlk satırlar, satır-sütun sayısı ve hedef değişken dağılımı
print("=== 3. Veri Seti İncelemesi ===")
print(df.head())
print(f"\nSatır ve sütun sayısı (shape): {df.shape}")
print("\nHedef değişken (churn) dağılımı (adet):")
print(df["churn"].value_counts())
print("\nHedef değişken (churn) dağılımı (%):")
print((df["churn"].value_counts(normalize=True) * 100).round(2))

# 4. Eksik değer kontrolü ve doldurma
# Not: Üretim projelerinde doldurma istatistikleri split sonrası train kümesinden
# öğrenilir; burada ödev akışındaki sıraya uygun sade bir uygulama gösterilmiştir.
print("\n=== 4. Eksik Değer Kontrolü ve Doldurma ===")
print("Doldurma öncesi eksik değerler:")
print(df.isna().sum())

df_clean = df.copy()
for sutun in ["yas", "gelir", "abonelik_suresi", "destek_talebi_sayisi"]:
    if df_clean[sutun].isna().any():
        df_clean[sutun] = df_clean[sutun].fillna(df_clean[sutun].median())

for sutun in ["sehir", "uyelik_tipi"]:
    if df_clean[sutun].isna().any():
        df_clean[sutun] = df_clean[sutun].fillna(df_clean[sutun].mode()[0])

print("\nDoldurma sonrası eksik değerler:")
print(df_clean.isna().sum())

# 7. Yeni öznitelik üretimi (feature engineering)
print("\n=== 7. Yeni Öznitelik Üretimi ===")
df_clean["destek_talebi_var_mi"] = (df_clean["destek_talebi_sayisi"] > 0).astype(int)
df_clean["aylik_destek_yogunlugu"] = (
    df_clean["destek_talebi_sayisi"] / df_clean["abonelik_suresi"].clip(lower=1)
).round(3)
print(
    df_clean[
        [
            "abonelik_suresi",
            "destek_talebi_sayisi",
            "destek_talebi_var_mi",
            "aylik_destek_yogunlugu",
        ]
    ].head()
)

# 5. Kategorik değişkenlerin One-Hot Encoding ile dönüştürülmesi
print("\n=== 5. One-Hot Encoding ===")
df_encoded = pd.get_dummies(
    df_clean,
    columns=["sehir", "uyelik_tipi"],
    drop_first=True,
    dtype=int,
)
print(f"Dönüşüm sonrası boyut: {df_encoded.shape}")
print(f"Sütunlar: {list(df_encoded.columns)}")

# 8. Train, Validation ve Test ayrımı (stratify ile sınıf dengesini koruyarak)
print("\n=== 8. Train / Validation / Test Ayrımı ===")
X = df_encoded.drop(columns=["churn"])
y = df_encoded["churn"]

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
)
print(f"Train: {len(X_train)} | Validation: {len(X_val)} | Test: {len(X_test)}")
print(
    f"Churn oranı -> Train: %{y_train.mean() * 100:.1f} | "
    f"Val: %{y_val.mean() * 100:.1f} | Test: %{y_test.mean() * 100:.1f}"
)

# 6. Sayısal değişkenleri ölçekleme (veri sızıntısını önlemek için split sonrası)
print("\n=== 6. Sayısal Değişkenleri Ölçekleme ===")
sayisal_sutunlar = [
    "yas",
    "gelir",
    "abonelik_suresi",
    "destek_talebi_sayisi",
    "aylik_destek_yogunlugu",
]
scaler = StandardScaler()

X_train_scaled = X_train.copy()
X_val_scaled = X_val.copy()
X_test_scaled = X_test.copy()

X_train_scaled[sayisal_sutunlar] = scaler.fit_transform(X_train[sayisal_sutunlar])
X_val_scaled[sayisal_sutunlar] = scaler.transform(X_val[sayisal_sutunlar])
X_test_scaled[sayisal_sutunlar] = scaler.transform(X_test[sayisal_sutunlar])
print(
    "StandardScaler yalnızca train kümesinde fit edildi; "
    "val ve test kümelerine transform uygulandı."
)

# 9. Modellerin eğitilmesi (Logistic Regression, KNN ve bonus Decision Tree)
print("\n=== 9. & 10. Model Eğitimi ve Validation Karşılaştırması ===")
modeller = {
    "Logistic Regression": (LogisticRegression(max_iter=1000, random_state=42), True),
    "KNN (k=7)": (KNeighborsClassifier(n_neighbors=7), True),
    "Decision Tree (Bonus)": (DecisionTreeClassifier(max_depth=4, random_state=42), False),
}

sonuclar = []
egitilmis_modeller = {}

for isim, (model, olcekli_kullan) in modeller.items():
    X_tr = X_train_scaled if olcekli_kullan else X_train
    X_va = X_val_scaled if olcekli_kullan else X_val
    model.fit(X_tr, y_train)
    y_val_pred = model.predict(X_va)

    sonuclar.append(
        {
            "Model": isim,
            "Accuracy": accuracy_score(y_val, y_val_pred),
            "Precision": precision_score(y_val, y_val_pred, zero_division=0),
            "Recall": recall_score(y_val, y_val_pred, zero_division=0),
            "F1-Score": f1_score(y_val, y_val_pred, zero_division=0),
        }
    )
    egitilmis_modeller[isim] = (model, olcekli_kullan)

sonuc_df = (
    pd.DataFrame(sonuclar)
    .sort_values(by=["F1-Score", "Accuracy"], ascending=False)
    .reset_index(drop=True)
)
print(sonuc_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

# 10. Validation sonucuna göre en iyi modelin seçimi
en_iyi_model_adi = sonuc_df.loc[0, "Model"]
en_iyi_model, en_iyi_olcekli = egitilmis_modeller[en_iyi_model_adi]
print(f"\nValidation F1-Score değerine göre seçilen model: {en_iyi_model_adi}")

# 11. Seçilen modelin test seti üzerinde değerlendirilmesi
print("\n=== 11. Test Seti Değerlendirmesi ===")
X_te = X_test_scaled if en_iyi_olcekli else X_test
y_test_pred = en_iyi_model.predict(X_te)

cm = confusion_matrix(y_test, y_test_pred)
acc = accuracy_score(y_test, y_test_pred)
prec = precision_score(y_test, y_test_pred, zero_division=0)
rec = recall_score(y_test, y_test_pred, zero_division=0)
f1 = f1_score(y_test, y_test_pred, zero_division=0)

print("Confusion Matrix (Satır: Gerçek, Sütun: Tahmin):")
print(cm)
print(f"Accuracy : {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall   : {rec:.4f}")
print(f"F1-Score : {f1:.4f}")
print("\nClassification Report:")
print(
    classification_report(
        y_test, y_test_pred, target_names=["Kalır (0)", "Ayrılır (1)"]
    )
)

# 12. Kısa yorum çıktısı
print("=== 12. Sonuç ve Yorum ===")
print(
    f"Validation kümesinde en yüksek F1-Score değerini {en_iyi_model_adi} "
    f"(F1={sonuc_df.loc[0, 'F1-Score']:.4f}, Accuracy={sonuc_df.loc[0, 'Accuracy']:.4f}) "
    f"elde etti ve test kümesinde Accuracy={acc:.4f}, F1-Score={f1:.4f} sonucuna ulaştı. "
    "Veri setindeki ayrılma olasılığı özniteliklerin doğrusal bir kombinasyonuyla "
    "ilişkili olduğu için ölçeklenmiş veride Logistic Regression, mesafe tabanlı "
    "KNN ve küçük örneklemde bölünmeleri daha hassas olan Decision Tree'ye kıyasla "
    "daha dengeli genelleme performansı sunmuştur."
)