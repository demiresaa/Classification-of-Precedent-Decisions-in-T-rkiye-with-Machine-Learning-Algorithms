import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report
import time
import csv

from TurkishStemmer import TurkishStemmer
from nltk.tokenize import word_tokenize
import nltk

# NLTK'nin tokenizasyon için gerekli olan 'punkt' veri kümesini indir
nltk.download('punkt')

# TurkishStemmer nesnesi oluştur
stemmer = TurkishStemmer()

# Metin ön işleme fonksiyonu
def preprocess_text(text):
    """
    Gelen metni tokenize eder, kelimeleri köklerine indirger ve tekrar birleştirir.
    """
    if pd.isnull(text):
        return ""  # Boş veya NaN değerleri boş stringe çevir
    tokens = word_tokenize(text)  # Metni kelimelere ayır
    stemmed_tokens = [stemmer.stem(token) for token in tokens]  # Her bir kelimeyi kök haline getir
    return ' '.join(stemmed_tokens)  # Kelimeleri tekrar birleştirerek string döndür

# Veriyi yükleme
data_path = 'C:\\Users\\Dell\\Desktop\\EmraHoca\\DataConvert\\KABIAD-RED.csv'  # Dosya yolunu kontrol edin
try:
    df_new = pd.read_csv(data_path, sep=';', encoding='utf-8')
    print("Veri başarıyla yüklendi.")
except FileNotFoundError:
    print(f"Hata: Dosya bulunamadı: {data_path}")
    exit()

# Metinlerin ön işlenmesi
df_new['Yeni_Metin_Filtrelenmis'] = df_new['Yeni_Metin_Filtrelenmis'].apply(preprocess_text)

# Hedef değişken
y = df_new['Sınıf']

# Vektörleştirici
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
X = vectorizer.fit_transform(df_new['Yeni_Metin_Filtrelenmis'])

# Veri setini bölüş
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Modeller ve hiperparametreler
param_grids = {
    'Random Forest': {
        'clf__n_estimators': [250,350],
        'clf__max_depth': [15,30]
    },
    'Neural Network': {
        'clf__hidden_layer_sizes': [ (200,)],
        'clf__alpha': [0.15,]
    }
}

models = {
    'Neural Network':MLPClassifier(max_iter=300),
    'Random Forest': RandomForestClassifier(),
}

# Sonuçları saklama
results = []
csv_rows = []  # CSV için satırları saklar

start_time = time.time()

# Modelleri çalıştırma
for model_name, model in models.items():
    print(f"\nModel: {model_name}")
    try:
        pipeline = Pipeline([
            ('clf', model)
        ])

        # Grid Search ile hiperparametre optimizasyonu
        grid_search = GridSearchCV(
            pipeline, param_grid=param_grids[model_name], cv=5, scoring='accuracy', n_jobs=-1
        )
        grid_search.fit(X_train, y_train)

        # En iyi model ve parametreler
        best_model = grid_search.best_estimator_
        best_params = grid_search.best_params_
        print(f"En iyi parametreler: {best_params}")

        # Test verisi üzerinde tahmin
        y_pred = best_model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, output_dict=True)

        # Sonuçları yazdır
        print(f"Doğruluk: {acc}")
        print(classification_report(y_test, y_pred))

        # Sonuçları listeye ekleme
        results.append({
            'Model': model_name,
            'Best Params': best_params,
            'Accuracy': acc,
            'Report': report
        })

        # CSV'ye satır ekleme
        csv_rows.append([
            model_name, acc, best_params, report['accuracy'],
            report['macro avg']['precision'], report['macro avg']['recall'], report['macro avg']['f1-score']
        ])

    except Exception as e:
        print(f"Hata - Model: {model_name}, Hata: {e}")
        csv_rows.append([model_name, f"Hata: {e}", "", "", "", "", ""])  # Hata bilgisi ekle

# CSV dosyasına yazma
csv_filename = "gridsearch_results.csv"
csv_header = ["Model", "Doğruluk", "En İyi Parametreler", "Genel Doğruluk", "Makro Ortalama Hassasiyet", "Makro Ortalama Geri Çağırma", "Makro Ortalama F1-Skoru"]
try:
    with open(csv_filename, 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(csv_header)
        writer.writerows(csv_rows)
    print(f"Sonuçlar {csv_filename} dosyasına kaydedildi.")
except Exception as e:
    print(f"CSV yazma hatası: {e}")

# En iyi sonucu bulma
best_result = max(results, key=lambda x: x['Accuracy']) if results else None
if best_result:
    print("\nEn İyi Sonuç:")
    print(best_result)
else:
    print("Hiç sonuç üretilemedi.")

end_time = time.time()
execution_time = end_time - start_time
print(f"Kodun çalışma süresi: {execution_time:.2f} saniye")
