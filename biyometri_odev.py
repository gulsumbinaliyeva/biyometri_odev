# Ödev: Biyometrik Sistemlere Giriş
# Öğrenci: Gülsüm Binaliyeva
# Öğrenci No: 22670310023
# Tarih: 08.03.2026
import numpy as np
import matplotlib.pyplot as plt


# 1. VERİ YÜKLEME VE ÖN İŞLEME


# Features.npz dosyasından biyometrik özellikleri yüklüyoruz
data = np.load('Features.npz')
Features = data['Features'] # Boyut: (10 zaman, 110 kişi, 6 özellik)

# Ödev gereği sadece ilk 100 kişinin verilerini filtreliyoruz
# Son 10 kişiyi (100-110 arası) analiz dışı bırakıyoruz
Features = Features[:, :100, :]

print("Veri boyutu:", Features.shape)

# 2. NORMALİZASYON (Min-Max Ölçekleme)


# Tüm değerleri [0, 1] aralığına çekmek için min ve max değerlerini buluyoruz
min_val = Features.min()
max_val = Features.max()

# Normalizasyon formülü: (x - min) / (max - min)
Features_norm = (Features - min_val) / (max_val - min_val)

print("Normalizasyon işlemi tamamlandı.")


# 3. SKOR HESAPLAMA FONKSİYONU (Matcher Modülü)


def compute_score(v1, v2):
    """
    İki özellik vektörü arasındaki Öklid mesafesini hesaplar 
    ve 1 / (1 + d) formülü ile benzerlik skoruna dönüştürür.
    """
    dist = np.linalg.norm(v1 - v2) # Öklid Mesafesi
    return 1 / (1 + dist)         # Benzerlik Skoru


# 4. GERÇEK (GENUINE) VE SAHTECİ (IMPOSTER) SKORLARIN HESAPLANMASI


genuine_scores = []
imposter_scores = []

num_samples, num_persons, _ = Features_norm.shape

# Gerçek (Genuine) Skorlar: Aynı kişiye ait farklı zamanlardaki kayıtlar karşılaştırılır
for person in range(num_persons):
    for i in range(num_samples):
        for j in range(i+1, num_samples):
            score = compute_score(Features_norm[i, person], Features_norm[j, person])
            genuine_scores.append(score)

# Sahteci (Imposter) Skorlar: Farklı kişilere ait kayıtlar karşılaştırılır
for i in range(num_persons):
    for j in range(i+1, num_persons):
        # İşlem yükünü dengelemek için her kişinin ilk kayıtlarını karşılaştırıyoruz
        score = compute_score(Features_norm[0, i], Features_norm[0, j])
        imposter_scores.append(score)

genuine_scores = np.array(genuine_scores)
imposter_scores = np.array(imposter_scores)

# 5. SKOR DAĞILIMI GRAFİĞİ (Distribution)


plt.figure(figsize=(8,5))
plt.hist(genuine_scores, bins=50, alpha=0.5, label="Genuine (Gerçek)", color='blue')
plt.hist(imposter_scores, bins=50, alpha=0.5, label="Imposter (Sahteci)", color='orange')
plt.xlabel("Benzerlik Skoru")
plt.ylabel("Frekans")
plt.title("Gerçek ve Sahteci Skor Dağılımları")
plt.legend()
plt.show()

# 6. FAR, FRR VE EER HESAPLAMALARI


# 0 ile 1 arasında 100 farklı eşik (threshold) değeri oluşturuyoruz
thresholds = np.linspace(0, 1, 100)
FAR = []
FRR = []

for thresh in thresholds:
    # Yanlış Kabul Oranı (FAR): Eşiği geçen sahtecilerin oranı
    far_val = np.sum(imposter_scores >= thresh) / len(imposter_scores)
    # Yanlış Ret Oranı (FRR): Eşiğin altında kalan gerçek kişilerin oranı
    frr_val = np.sum(genuine_scores < thresh) / len(genuine_scores)
    
    FAR.append(far_val)
    FRR.append(frr_val)

FAR = np.array(FAR)
FRR = np.array(FRR)

# Eşit Hata Oranı (EER): FAR ve FRR'nin birbirine en yakın olduğu noktadır
eer_index = np.argmin(np.abs(FAR - FRR))
EER = FAR[eer_index]
print(f"Hesaplanan EER Değeri: {EER:.4f}")


# 7. FAR - FRR VE EER GRAFİĞİ


plt.figure(figsize=(8,5))
plt.plot(thresholds, FAR, label="FAR (Yanlış Kabul)", color='blue')
plt.plot(thresholds, FRR, label="FRR (Yanlış Ret)", color='orange')
plt.scatter(thresholds[eer_index], EER, color='red', zorder=5, label=f"EER ({EER:.2f})")
plt.xlabel("Eşik Değeri (Threshold)")
plt.ylabel("Hata Oranı")
plt.title("Eşik Değerine Göre FAR ve FRR Değişimi")
plt.legend()
plt.grid(True)
plt.show()


# 8. FAR vs FRR GRAFİĞİ (DET Curve)


plt.figure(figsize=(8,5))
plt.plot(FAR, FRR, color='purple', linewidth=2)
plt.xlabel("FAR (False Acceptance Rate)")
plt.ylabel("FRR (False Rejection Rate)")
plt.title("FAR vs FRR Değişimi")
plt.grid(True)
plt.show()