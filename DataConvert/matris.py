import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GridSearchCV, cross_val_predict, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingClassifier
import time
import numpy as np
import csv
from TurkishStemmer import TurkishStemmer
from nltk.tokenize import word_tokenize
from sklearn.metrics import f1_score, make_scorer, accuracy_score, recall_score, precision_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import nltk
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# nltk bağımlılıklarını indir
nltk.download('punkt')

# Başlangıç zamanını kaydet
start_time = time.time()

# Türkçe için Stemmer nesnesi
stemmer = TurkishStemmer()

# Stemming fonksiyonu
def stem_text(text):
    try:
        words = word_tokenize(text)
        stemmed_words = [stemmer.stem(word) for word in words]
        return " ".join(stemmed_words)
    except Exception as e:
        print(f"Stemming hatası: {e}")
        return text

# Metrik hesaplama fonksiyonu (Cross Validation ile)
def calculate_metrics(model, X, y):
    y_pred = cross_val_predict(model, X, y, cv=StratifiedKFold(n_splits=5), n_jobs=-1)
    accuracy = accuracy_score(y, y_pred)
    f1 = f1_score(y, y_pred, average='weighted')
    recall = recall_score(y, y_pred, average='weighted')
    precision = precision_score(y, y_pred, average='weighted')
    return accuracy, f1, recall, precision

# Veri yükleme (Her sınıf için 2000 örnek, toplam 6000 veri olduğunu varsayalım)
data_path = 'C:\\Users\\Dell\\Desktop\\EmraHoca\\DataConvert\\SampledData4.csv'  # Kendi dosya yolunuzla değiştirin.
try:
    df = pd.read_csv(data_path, sep=';', encoding='utf-8')
except FileNotFoundError:
    print(f"Hata: Dosya bulunamadı: {data_path}")
    exit()

# Stemming işlemi
df['Yeni_Metin_Filtrelenmis'] = df['Yeni_Metin_Filtrelenmis'].apply(stem_text)

# Özellikler ve hedef
metinler = df['Yeni_Metin_Filtrelenmis']

# Sınıfları LabelEncoder ile sayısal hale getir
label_encoder = LabelEncoder()
siniflar = label_encoder.fit_transform(df['Sınıf'])
# print(siniflar)  # Düzgün dönüştürüldüğünden emin olmak için yazdırabilirsiniz

# TF-IDF vektörleştirici
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))

# Model ve hiperparametreler (örnek değerlerle)
models_with_params = [
    ("Gradient Boosting", GradientBoostingClassifier(), {
        'clf__learning_rate': [0.15],
        'clf__n_estimators': [270],
        'clf__max_depth': [7]
    })
]

# Sonuçları saklamak için listeler
results = []
csv_rows = []

for model_name, model, params in models_with_params:
    print(f"\nModel: {model_name}")
    try:
        # Pipeline oluşturma: önce vektörleştirme, sonra sınıflandırıcı
        pipeline = Pipeline([
            ('vectorizer', vectorizer),
            ('clf', model)
        ])
        
        # GridSearchCV ile hiperparametre optimizasyonu
        grid_search = GridSearchCV(
            pipeline,
            param_grid=params,
            cv=StratifiedKFold(n_splits=5),
            scoring=make_scorer(f1_score, average='weighted'),
            n_jobs=-1
        )
        grid_search.fit(metinler, siniflar)

        # En iyi modeli ve parametreleri alıyoruz
        best_model = grid_search.best_estimator_
        best_params = grid_search.best_params_
        
        # Metrikleri hesapla
        accuracy, f1, recall, precision = calculate_metrics(best_model, metinler, siniflar)
        
        print(f"En iyi parametreler: {best_params}")
        print(f"Çapraz doğrulama doğruluğu: {accuracy:.4f}")
        print(f"F1-Score (Weighted): {f1:.4f}")
        print(f"Recall (Weighted): {recall:.4f}")
        print(f"Precision (Weighted): {precision:.4f}")
        
        # Sonuçları kaydet
        results.append({
            'Model': model_name,
            'Best Params': best_params,
            'Accuracy': accuracy,
            'F1-Score': f1,
            'Recall': recall,
            'Precision': precision
        })
        csv_rows.append([model_name, best_params, accuracy, f1, recall, precision])

    except Exception as e:
        print(f"Hata - Model: {model_name}, Hata: {e}")
        csv_rows.append([model_name, "Hata", str(e)])

# CSV sonuçlarını kaydet
csv_filename = "REDIAD_GRB.csv"
csv_header = ["Model", "En İyi Parametreler", "Doğruluk", "F1-Score", "Recall", "Precision"]
try:
    with open(csv_filename, 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(csv_header)
        writer.writerows(csv_rows)
    print(f"Sonuçlar {csv_filename} dosyasına kaydedildi.")
except Exception as e:
    print(f"CSV yazma hatası: {e}")

# En iyi sonucu yazdır (Şimdi F1-skoruna göre)
if results:
    best_result = max(results, key=lambda x: x['F1-Score'])
    print("\nEn İyi Sonuç:")
    print(best_result)
else:
    print("Hiç sonuç üretilemedi.")

# -------------------------------
# Confusion Matrix Görselleştirmesi
# -------------------------------
try:
    # Best model ile tahminler (StratifiedKFold kullanılarak)
    y_pred = cross_val_predict(best_model, metinler, siniflar, cv=StratifiedKFold(n_splits=5), n_jobs=-1)
    
    # print(type(y_pred))
    # print(y_pred)

    # Confusion matrix hesaplama (sınıf sırasını belirtmek faydalı)
    # cm = confusion_matrix(siniflar, y_pred, labels=['1', '2', '3']) # Yanlış kullanım
    cm = confusion_matrix(siniflar, y_pred, labels=np.unique(siniflar))  # Doğru kullanım (LabelEncoder sonrası)

    
    # Turkuaz (#40E0D0) ile Turuncu (#FFA500) renk geçişine sahip özel colormap oluşturma
    colors = ['#40E0D0', '#FFA500']
    custom_cmap = LinearSegmentedColormap.from_list("TuruncuTurkuaz", colors, N=256)
    
    plt.figure(figsize=(7, 6), facecolor='white')
    ax = sns.heatmap(cm,
                     annot=True,
                     fmt='d',  # Tamsayı formatında göster
                     cmap=custom_cmap,
                     cbar=True,
                     linewidths=0.5,
                     linecolor='black',
                     square=True)
    
    ax.set_title('Confusion Matrix', fontsize=16, pad=16)
    ax.set_xlabel('Tahmin Edilen', fontsize=14)
    ax.set_ylabel('Gerçek', fontsize=14)
    #  ax.xaxis.set_ticklabels(['1', '2', '3']) # Yanlış
    #  ax.yaxis.set_ticklabels(['1', '2', '3'], rotation=0) # Yanlış
    ax.xaxis.set_ticklabels(label_encoder.classes_)  # LabelEncoder kullanılıyorsa, orijinal etiketleri kullanın
    ax.yaxis.set_ticklabels(label_encoder.classes_, rotation=0)  # LabelEncoder kullanılıyorsa, orijinal etiketleri kullanın

    plt.tight_layout()
    plt.show()
except Exception as e:
    print("Confusion Matrix oluşturulurken hata: ", e)

# Kod çalışma süresi
end_time = time.time()
execution_time = end_time - start_time
print(f"Kodun çalışma süresi: {execution_time:.2f} saniye")