import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from transformers import BertTokenizerFast, BertForSequenceClassification, Trainer, TrainingArguments
from transformers import EarlyStoppingCallback
from datasets import Dataset
import numpy as np
import time

# Başlangıç zamanını kaydet
start_time = time.time()

# Cihazı belirle (sadece CPU)
device = "cpu"
print(f"Using device: {device}")

# Veri yükleme
data_path = 'C:\\Users\\Dell\\Desktop\\EmraHoca\\DataConvert\\SampledData2.csv'
try:
    df = pd.read_csv(data_path, sep=';', encoding='utf-8')
except FileNotFoundError:
    print(f"Hata: Dosya bulunamadı: {data_path}")
    exit()

# Eksik değer kontrolü
if df.isnull().values.any():
    print("Eksik veri tespit edildi. Temizleniyor...")
    df = df.dropna()

# Hedef ve özellikler
texts = df['Yeni_Metin_Filtrelenmis'].tolist()
labels = df['Sınıf'].tolist()

# Etiketleri 0'dan başlayacak şekilde ayarla
min_label = min(labels)
labels = [label - min_label for label in labels]

# BERT Model için veri hazırlama
tokenizer = BertTokenizerFast.from_pretrained("dbmdz/bert-base-turkish-cased")

def tokenize_function(examples):
    return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=256, return_tensors="pt")

# Datasets objelerine dönüştürme
train_texts, val_texts, train_labels, val_labels = train_test_split(texts, labels, test_size=0.2, random_state=42, stratify=labels)
train_dataset = Dataset.from_dict({'text': train_texts, 'label': train_labels})
val_dataset = Dataset.from_dict({'text': val_texts, 'label': val_labels})

# Tokenize edilen veri seti
tokenized_train_dataset = train_dataset.map(tokenize_function, batched=True)
tokenized_val_dataset = val_dataset.map(tokenize_function, batched=True)

tokenized_train_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'label'])
tokenized_val_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'label'])

# BERT için eğitim ve değerlendirme
try:
    num_labels = len(np.unique(labels))
    model = BertForSequenceClassification.from_pretrained("dbmdz/bert-base-turkish-cased", num_labels=num_labels)

    # Eğitim argümanları
    training_args = TrainingArguments(
        output_dir="./results",
        evaluation_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,  # Daha düşük öğrenme oranı
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=10,  # Daha fazla epoch
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model='eval_f1',
        logging_steps=50,
        save_total_limit=2,
        fp16=False,
        logging_dir='./logs'
    )

    # Değerlendirme metriği
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        labels = labels.flatten() if isinstance(labels, np.ndarray) else np.array(labels).flatten()
        f1 = f1_score(labels, predictions, average='weighted', zero_division=0)
        return {"f1": f1}

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train_dataset,
        eval_dataset=tokenized_val_dataset,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=5)]  # Sabır değeri artırıldı
    )

    # Eğitim
    trainer.train()
    eval_results = trainer.evaluate()

    # Test sonuçlarını al ve F1 skorunu hesapla
    predictions = trainer.predict(tokenized_val_dataset).predictions.argmax(-1)
    f1 = f1_score(val_labels, predictions, average='weighted', zero_division=0)
    print(f"\nF1 Skoru: {f1:.4f}")

except Exception as e:
    print(f"Hata: {e}")

# Çalışma süresini yazdır
end_time = time.time()
execution_time = end_time - start_time
print(f"Kodun çalışma süresi: {execution_time:.2f} saniye")
