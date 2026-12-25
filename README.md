# Müşteri Ayrılma (Churn) Tahmini – Temel Makine Öğrenmesi Akışı

Türkiye Yapay Zeka Akademisi Makine Öğrenmesi Ara Ödevi kapsamında, temel bir
sınıflandırma problemi üzerinde uçtan uca makine öğrenmesi akışı uygulanmıştır.

## Projenin Amacı

Sentetik olarak üretilen 400 satırlık müşteri verisi kullanılarak müşterilerin
abonelikten ayrılıp ayrılmayacağını (`churn`: 0 = kalır, 1 = ayrılır) tahmin
etmektir. Proje; eksik veri doldurma, yeni öznitelik üretimi, One-Hot Encoding,
stratified train/validation/test ayrımı, veri sızıntısız ölçekleme ve model
karşılaştırması adımlarını içerir.

## Dosya Yapısı

- `musteri_ayrilma_tahmini.py`: Tüm veri ön işleme, modelleme ve değerlendirme akışı
- `requirements.txt`: Gerekli Python kütüphaneleri
- `README.md`: Proje açıklaması ve sonuç özeti
- `musteri_churn_verisi.csv`: 400 satırlık sentetik müşteri veri seti

## Kurulum ve Çalıştırma

```powershell
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
python musteri_ayrilma_tahmini.py