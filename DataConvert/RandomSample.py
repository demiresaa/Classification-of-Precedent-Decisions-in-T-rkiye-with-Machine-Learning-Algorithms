import pandas as pd

# Excel dosyasını belirtilen yoldan veri çerçevesine yükle
df = pd.read_csv('C:\\Users\\Dell\\Desktop\\EmraHoca\\Sonuclar\\Kitap1.csv', sep=';', encoding='utf-8')

# "Sınıf" sütununun mevcut olup olmadığını kontrol et
if 'Sınıf' not in df.columns:
    raise ValueError("Sınıf sütunu dosyada bulunamadı! Dosya yapısını tekrar kontrol edin.")

# Benzersiz sınıfları al ve eksik olanları temizle
unique_classes = df['Sınıf'].dropna().unique()

# Eğer sınıflar boşsa hata ver
if len(unique_classes) == 0:
    raise ValueError("Sınıf sütununda hiçbir veri bulunmuyor! Girdi dosyasını kontrol edin.")

# Her sınıftan maksimum 1000 veri seçilecek
sampled_data = []

for cls in unique_classes:
    # Belirtilen sınıfa ait verileri filtrele
    class_samples = df[df['Sınıf'] == cls]
    
    # Eğer sınıfa ait veri varsa
    if not class_samples.empty:
        if len(class_samples) >= 4000:
            # Her sınıftan maksimum 1000 rastgele veri seç
            sampled = class_samples.sample(5000, random_state=42)
        else:
            # Yeterli veri yoksa mevcut tüm verileri al
            sampled = class_samples
        sampled_data.append(sampled)
    else:
        print(f"Uyarı: '{cls}' sınıfı için uygun veri bulunamadı.")

# Her sınıfın örneklerini birleştirip büyük bir veri çerçevesi oluştur
final_df = pd.concat(sampled_data)

# Satırları karıştır ve indeksi sıfırla
final_df = final_df.sample(frac=1, random_state=42).reset_index(drop=True)

# Sonuç veri çerçevesini Excel formatında kaydet
output_path = 'C:\\Users\\Dell\\Desktop\\EmraHoca\\DataConvert\\SampledData4.csv'
final_df.to_csv(output_path, index=False,encoding='utf-8',sep=';',)

# Kullanıcıyı işlemin tamamlandığı konusunda bilgilendir
print(f"Yeni veri seti '{output_path}' dosyasına başarıyla kaydedildi.")
