import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GridSearchCV, cross_val_score, cross_val_predict, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingClassifier
import time
import numpy as np
import csv
from TurkishStemmer import TurkishStemmer
from nltk.tokenize import word_tokenize
from sklearn.metrics import f1_score, make_scorer, accuracy_score, recall_score, precision_score, classification_report
from sklearn.preprocessing import LabelEncoder
import nltk

# nltk bağımlılıklarını indir
nltk.download('punkt')

# Başlangıç zamanını kaydet
start_time = time.time()

# Türkçe için SnowballStemmer nesnesi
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

# Metrik hesaplama fonksiyonu
def calculate_metrics(model, X, y):
    y_pred = cross_val_predict(model, X, y, cv=StratifiedKFold(n_splits=5), n_jobs=-1)
    accuracy = accuracy_score(y, y_pred)
    f1 = f1_score(y, y_pred, average='weighted')
    recall = recall_score(y, y_pred, average='weighted')
    precision = precision_score(y, y_pred, average = 'weighted')
    return accuracy, f1, recall, precision

# Veri yükleme
data_path = 'C:\\Users\\Dell\\Desktop\\EmraHoca\\DataConvert\\REDIAD-KAB.csv'
try:
    df = pd.read_csv(data_path, sep=';', encoding='utf-8')
except FileNotFoundError:
    print(f"Hata: Dosya bulunamadı: {data_path}")
    exit()

# Stemming işlemi uygulama
df['Yeni_Metin_Filtrelenmis'] = df['Yeni_Metin_Filtrelenmis'].apply(stem_text)

# Hedef ve özellikler
metinler = df['Yeni_Metin_Filtrelenmis']
siniflar = df['Sınıf']

# Model ve parametreler
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))

models_with_params = [
    ("Gradient Boosting", GradientBoostingClassifier(), {
        'clf__learning_rate': [ 0.15],
        'clf__n_estimators': [270],
        'clf__max_depth': [7]
    })
]

# Sonuçlar için liste
results = []
csv_rows = []

# Eğitim ve değerlendirme
for model_name, model, params in models_with_params:
    print(f"\nModel: {model_name}")
    try:
        pipeline = Pipeline([
            ('vectorizer', vectorizer),
            ('clf', model)
        ])
        
        # Grid Search ile hiperparametre optimizasyonu
        grid_search = GridSearchCV(
            pipeline,
            param_grid=params,
            cv=StratifiedKFold(n_splits=5),
        scoring=make_scorer(f1_score, average='weighted'),  # average parametresini ekledik
            n_jobs=-1
        )
        grid_search.fit(metinler, siniflar)

        # En iyi modeli ve parametreleri kaydet
        best_model = grid_search.best_estimator_
        best_params = grid_search.best_params_
        
        # Metrik hesaplama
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

# Çalışma süresini yazdır
end_time = time.time()
execution_time = end_time - start_time
print(f"Kodun çalışma süresi: {execution_time:.2f} saniye")























