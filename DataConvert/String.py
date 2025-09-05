import pandas as pd
import string
import re
from collections import Counter
from nltk.corpus import stopwords
import time
"""
start_time = time.time()

df = pd.read_csv('C:\\Users\\Dell\\Desktop\\EmraHoca\\SonCıktı5.csv',sep=";")

if 'Metin' in df.columns and 'Hüküm' in df.columns:
    # 'Column6' sütunundaki her satır için noktalama işaretlerini ve sayıları temizleme
    df['Yeni_Metin'] = df['Metin'].astype(str).apply(lambda x: ''.join(char for char in x if char not in string.punctuation and not char.isdigit())) 

    # Sadece 'Yeni_Metin' ve 'Column5' sütunlarını içeren yeni bir DataFrame oluştur
    df_new = df[['Yeni_Metin', 'Hüküm']]
    df_new = df_new[df_new['Yeni_Metin'].str.len() > 1000]
    df_new['Kelime_Sayisi'] = df_new['Yeni_Metin'].str.split().apply(len)

# Kelime frekanslarını bulmak için bir sözlük oluşturalım
    all_words = ' '.join(df_new['Yeni_Metin']).split()
    word_counts = Counter(all_words)

    stop_words = set(stopwords.words('turkish'))

    # Frekansı 5'ten az olan kelimeleri çıkaracağımız bir fonksiyon
    def remove_rare_words(text, word_counts, stop_words):
            text = text.lower()  # Metni küçük harfe dönüştür
            if len(text) < 1000:  # Karakter sayısı 1000'den az olan metinleri çıkar
                return ''
            words = text.split()
            filtered_words = [word for word in words if word_counts[word] >= 5 and word not in stop_words]
            return ' '.join(filtered_words)

    # df_new['Yeni_Metin_Filtrelenmis'] sütunu oluşturulurken, eksik argümanlar tamamlanmalı:
    df_new['Yeni_Metin_Filtrelenmis'] = df_new['Yeni_Metin'].apply(remove_rare_words, args=(word_counts, stop_words))


    # Yeni DataFrame'i CSV dosyasına kaydet
    df_new.to_csv('temizlenmis_veri.csv', index=False, encoding='utf-8',sep=";")
    print("CSV dosyası başarıyla oluşturuldu: temizlenmis_veri.csv")
else:
    print("Hata: 'Column6' veya 'Column5' sütunları bulunamadı.")

end_time = time.time()
execution_time = end_time - start_time
print(f"Kodun çalışma süresi: {execution_time:.2f} saniye")

"""

df = pd.read_csv('C:\\Users\\Dell\\Desktop\\EmraHoca\\LastDoc2.csv', sep=';', encoding='utf-8')

classification_rules = {
1: ["REDDİNE", "reddine","REDDİ"],
2: ["KABULÜNE", "kabulüne","KABULÜ"],
3: ["iadesine", "İADESİNE"], 
   # 4: ["İPTALİNE", "iptaline","İPTALİ","iptali"],
    #5: ["GÖNDERİLMESİNE", "gönderilmesine"],
    #6: ["YARGI YERİ OLARAK BELİRLENMESİNE"],
    #7: ["GÖREVSİZLİĞİNE", "görevsizliğine"],
    #8: ["KALDIRILMASINA", "kaldırılmasına"],
    #9:["KARAR VERİLMESİNE YER OLMADIĞINA","karar verilmesine yer olmadığına"],
    #10:["GERİ ÇEVRİLMESİNE"],
    #11: ["AÇILMAMIŞ SAYILMASINA", "DAVANIN AÇILMAMIŞ SAYILMASINA", "davanın açılmamış sayılmasına", "açılmamış sayılmasına"],
    #12:["Diğer"]
}

# Sınıflandırma fonksiyonu
def classify_hukum(text):
    for class_id, keywords in classification_rules.items():
        for keyword in keywords:
            if keyword in text:
                return class_id
    return None  # Eğer hiçbir sınıfa uymuyorsa

# Hüküm sütununu sınıflandır
df["Sınıf"] = df["Hüküm"].apply(classify_hukum)
df.to_csv("Hukum_siniflandirma2.csv", index=False,encoding="utf-8")

print("Veriler 'hukuk_siniflandirma.csv dosyasına kaydedildi.")