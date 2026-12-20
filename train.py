# src/train.py
import os
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

from preprocess import preprocess_document

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, 'data', 'corpus.csv')
MODEL_DIR = os.path.join(BASE_DIR, 'models')
MODEL_PATH = os.path.join(MODEL_DIR, 'tfidf_logreg.pkl')
VECTORIZER_PATH = os.path.join(MODEL_DIR, 'tfidf_vectorizer.pkl')


def load_corpus(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, encoding='utf-8')
    if not {'text', 'label'}.issubset(df.columns):
        raise ValueError('corpus.csv должен содержать колонки text и label')
    return df


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)

    df = load_corpus(DATA_PATH)
    print(f'Загружено предложений: {len(df)}')
    print(f'Требований (label=1): {int(df["label"].sum())}')

    X_raw = df['text'].astype(str).values
    y = df['label'].astype(int).values

    # Предобработка
    X = [' '.join(preprocess_document(t)) for t in X_raw]

    # Векторизация
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=5000)
    X_vec = vectorizer.fit_transform(X)

    # Разбиение (стратифицированное)
    X_train, X_test, y_train, y_test = train_test_split(
        X_vec, y, test_size=0.2, random_state=42, stratify=y
    )

    # Обучение
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train, y_train)

    # Оценка
    y_pred = model.predict(X_test)
    print('\nОтчет по классификации:')
    print(classification_report(
        y_test, y_pred,
        target_names=['не требование', 'требование'],
        zero_division=0
    ))

    # Сохранение
    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    print(f'\nМодель сохранена: {MODEL_PATH}')
    print(f'Векторизатор сохранен: {VECTORIZER_PATH}')


if __name__ == '__main__':
    main()