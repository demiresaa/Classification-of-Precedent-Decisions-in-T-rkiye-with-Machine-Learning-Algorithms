import pandas as pd
from collections import Counter

# Excel dosyasını okuma
df = pd.read_excel('C:\\Users\\Dell\\Desktop\\Kitap2.xlsx',sheet_name="ConvertedKarar")
print(df.columns)  # Sütun adlarını yazdır

# Sütun adlarını temizleme (boşlukları kaldırma)
df.columns = df.columns.str.strip()

# Kontrol et: 'Column6' sütunu mevcut mu?
if 'Column5' in df.columns:
    # Tüm hücreleri tek bir dize haline getirme (float değerleri str'e dönüştürme)
    text = ' '.join(df['Column5'].astype(str).tolist())
    
    # Kelimelerin frekansını hesaplama
    word_counts = Counter(text.split())
    
    # Frekans sırasına göre sıralama (büyükten küçüğe)
    sorted_word_counts = sorted(word_counts.items(), key=lambda x: x[1], reverse=True)
    
    # Frekansı 1 olan kelimeleri yazdırma
    print("Frekansı 1 olan kelimeler:")
    with open('HukumFrekans10.txt', 'w', encoding='utf-8') as f:  # Dosya açma
        for word, count in sorted_word_counts:
            if count >10:
                f.write(f'{word}: {count}\n')  # Dosyaya yazma
else:
    print("Hata: 'Column5' sütunu bulunamadı.")