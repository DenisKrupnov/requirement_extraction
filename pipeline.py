# src/pipeline.py
import os
import sys
import joblib
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE_DIR, 'src'))

from preprocess import preprocess_document, split_sentences
from extract_entities import extract_entities

MODEL_DIR = os.path.join(BASE_DIR, 'models')
MODEL_PATH = os.path.join(MODEL_DIR, 'tfidf_logreg.pkl')
VECTORIZER_PATH = os.path.join(MODEL_DIR, 'tfidf_vectorizer.pkl')
SAMPLE_PATH = os.path.join(BASE_DIR, 'data', 'sample_tz.txt')
OUTPUT_PATH = os.path.join(BASE_DIR, 'extracted_requirements.csv')


def load_models():
    if not (os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH)):
        raise FileNotFoundError(
            'Модели не найдены. Сначала запустите: python src/train.py'
        )
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    return model, vectorizer


def process_document(text: str, model, vectorizer) -> pd.DataFrame:
    raw_sentences = split_sentences(text)
    processed = preprocess_document(text)

    X_vec = vectorizer.transform(processed)
    predictions = model.predict(X_vec)

    results = []
    for sent, pred in zip(raw_sentences, predictions):
        if int(pred) == 1:
            entities = extract_entities(sent)
            results.append({
                'sentence': sent,
                'actor': entities['actor'],
                'action': entities['action'],
                'object': entities['object'],
                'condition': entities['condition'],
            })

    return pd.DataFrame(
        results,
        columns=['sentence', 'actor', 'action', 'object', 'condition']
    )


def main():
    model, vectorizer = load_models()

    with open(SAMPLE_PATH, 'r', encoding='utf-8') as f:
        document_text = f.read()

    requirements_df = process_document(document_text, model, vectorizer)
    requirements_df.to_csv(OUTPUT_PATH, index=False, encoding='utf-8')

    print(f'Извлечено требований: {len(requirements_df)}')
    print(f'Результат сохранен: {OUTPUT_PATH}')
    print('\nПервые строки результата:')
    print(requirements_df.head().to_string(index=False))


if __name__ == '__main__':
    main()