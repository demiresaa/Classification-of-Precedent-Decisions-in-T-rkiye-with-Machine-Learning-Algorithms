import re
import pandas as pd
from bs4 import BeautifulSoup
import time
import numpy as np
start_time = time.time()

# Regex pattern'lerini tanımla
daire_pattern = r"T\.C\.(.*?)(?:MAHKEMESİ|DAİRESİ)"
esas_no_pattern = r"ESAS NO.*?:\s*([\d/]+)"
karar_no_pattern = r"KARAR NO.*?:\s*([\d/]+)"
dava_pattern = r"(?:DAVA\s*[:\t]*|DAVANIN KONUSU\s*[:\t]*)(?:<br\s*/?>\s*)*(.*?)(?=\s*DAVA TARİHİ|$)"
hukum_pattern = r"(?:HÜKÜM|KARAR|SONUÇ|H Ü K Ü M|K A R A R)\s*:\s*(?:\S+\s+)(\S+.*?)(?=Verildi|$)"
metin_pattern = r"DAVA TARİHİ\s*[:\t]*(.*)"

# Dava ve Hüküm kelimeleri
dava_kelimeleri = [
    "Kiymetli Evrak İptali", "Kararının İptali", "Evrak İptali",
    "Hakem Kararının İptali", "Menfi Tespit-Çek İptali",
    "Marka İle İlgili YİDK Kararının İptali", "İtirazın İptali",
    "Menfi Tespit", "İstirdat", "Genel Kurul Kararının İptali",
    "Ticari Şirket", "Tazminat", "Cismani Zarar Sebebiyle Açılan Tazminat",
    "Trafik Kazasından Dolayı Kaynaklanan Tazminat", "Alacak",
    "Hükümsüzlük", "Marka", "Kayıt Kabul", "Tapu İptali ve Tescil",
    "Maddi ve Manevi Tazminat", "İflas", "Fesih ve Tasfiye", "Şirketin İhyası"
]

hukum_kelimeleri = [
    "REDDİNE", "KABULÜNE", "KISMEN KABULÜNE", "KISMEN REDDİNE", "KABULÜ","REDDİ","İADESİ","İPTALİ", "BİRLEŞTİRİLMESİNE"
    "İADESİNE", "DAVANIN İADESİNE", "DAVANIN İPTALİNE", 
    "İPTALİNE", "DAVANIN AÇILMAMIŞ SAYILMASINA","AÇILMAMIŞ SAYILMASINA", "USULDEN REDDİNE", 
    "ESASTAN REDDİNE", "feragat nedeniyle davanın REDDİNE", 
    "REDDİ KALDIRILMASINA", "GÖREVSİZLİĞİNE", "YARGI YERİ OLARAK BELİRLENMESİNE", 
    "KALDIRILMASINA", "GÖNDERİLMESİNE", "İSTİNAF BAŞVURUSUNUN ESASTAN REDDİNE","KARAR VERİLMESİNE YER OLMADIĞINA","GERİ ÇEVRİLMESİNE","İPTALİ",
    "reddine", "kabulüne", "kısmen kabulüne", "kısmen reddine", 
"iadesine", "davanın iadesine", "davanın iptaline", 
"iptaline", "davanın açılmamış sayılmasına", "usulden reddine", 
"esastan reddine", "feragat nedeniyle davanın reddine", 
"reddi kaldırılmasına", "görevsizliğine", "yargı yeri olarak belirlenmesine", 
"kaldırılmasına", "gönderilmesine", "istinaf başvurusunun esastan reddine","açılmamış sayılmasına","davanın açılmamış sayılmasına","geri çevrilmesine","Diğer","iptali","karar verilmesine yer olmadığına"
]

# Veriyi bir listeye dönüştür
data = []
file_path = "C:\\Users\\Dell\\Desktop\\EmraHoca\\Kararlar\\Kararlar.txt"

# HTML verisini oku ve işleme al
with open(file_path, "r", encoding="utf-8") as file:
    html_contents = file.readlines()
   
    for html_content in html_contents:
        if not html_content.strip():
            continue
       
        soup = BeautifulSoup(html_content, 'html.parser')
        text_content = soup.get_text()

        daire = re.search(daire_pattern, text_content, re.DOTALL | re.IGNORECASE)
        esas_no = re.search(esas_no_pattern, text_content, re.DOTALL | re.IGNORECASE)
        karar_no = re.search(karar_no_pattern, text_content, re.DOTALL | re.IGNORECASE)
        dava_konusu_match = re.search(dava_pattern, text_content, re.IGNORECASE | re.DOTALL)
        hukum = re.search(hukum_pattern, text_content, re.DOTALL | re.IGNORECASE)

        # Dava konusunu sınıflandır
        dava_konusu = "Diğer"
        if dava_konusu_match:
            dava_konusu_text = dava_konusu_match.group(1).strip()
            for kelime in dava_kelimeleri:
                if kelime in dava_konusu_text:
                    dava_konusu = kelime
                    break

        # Hüküm sonucunu sınıflandır
        hukum_sonucu = "Diğer"
        if hukum:
            hukum_text = hukum.group(1)
            for kelime in hukum_kelimeleri:
                if kelime in hukum_text:
                    hukum_sonucu = kelime
                    break

        # Metin sütununu al
        metin_sutunu = re.search(metin_pattern, text_content, re.DOTALL | re.IGNORECASE)
        metin = metin_sutunu.group(0).strip() if metin_sutunu else ""

        # Listeye ekle
        data.append({
            "Daire": daire.group(1).strip() if daire else "",
            "Esas No": esas_no.group(1).strip() if esas_no else "",
            "Karar No": karar_no.group(1).strip() if karar_no else "",
            "Dava Konusu": dava_konusu,
            "Hüküm": hukum_sonucu,
            "Metin": metin
        })

# İlk aşama: Veriyi CSV'ye kaydet
df = pd.DataFrame(data)
csv_path = "ConvertedKarar.csv"
df.to_csv(csv_path, index=False, encoding="utf-8")
print(f"Veriler '{csv_path}' dosyasına başarıyla kaydedildi.")

# İkinci aşama: Rastgele satır seçme işlemi (Değiştirildi)
final_df = pd.DataFrame(columns=["Daire", "Esas No", "Karar No", "Dava Konusu", "Hüküm", "Metin"])

# Her bir hüküm kelimesi için rastgele satır seç
for hukum in hukum_kelimeleri:
    filtered_df = df[df["Hüküm"] == hukum]  # Hüküm kelimesine göre filtrele
    if len(filtered_df) > 0:  # Eğer filtrelenen veri varsa

        #Boş değerleri filtrele (ÖNEMLİ DEĞİŞİKLİK)
        filtered_df = filtered_df.replace('',np.nan).dropna(subset=["Daire", "Esas No", "Karar No", "Dava Konusu", "Hüküm", "Metin"],how='all')

        if len(filtered_df) > 0: #Filtreleme sonrası veri kalmış mı kontrolü
            sampled_df = filtered_df.sample(n=min(10000, len(filtered_df)), random_state=42)  # 3000 satır seç veya mevcut olan kadar
            final_df = pd.concat([final_df, sampled_df], ignore_index=True)

output_file_path = "SonCıktı5.csv"
final_df.to_csv(output_file_path, index=False, encoding="utf-8",sep=";")
print(f"Toplam {len(final_df)} satır veri '{output_file_path}' dosyasına başarıyla kaydedildi.")

end_time = time.time()
execution_time = end_time - start_time
print(f"Kodun çalışma süresi: {execution_time:.2f} saniye")
