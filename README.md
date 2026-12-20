# Requirement Extractor

Система автоматического извлечения требований из русскоязычных текстовых документов.
Прототип: классификация предложений (TF-IDF + Logistic Regression) + правиловое извлечение сущностей.

## Структура

- `data/corpus.csv` — размеченный корпус: 100 предложений, 30 из них — требования.
- `data/sample_tz.txt` — пример документа для проверки пайплайна.
- `src/preprocess.py` — очистка, лемматизация, разбиение на предложения.
- `src/train.py` — обучение и оценка классификатора.
- `src/extract_entities.py` — извлечение сущностей (actor/action/object/condition).
- `src/pipeline.py` — сквозной пайплайн обработки документа.

## Установка

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python -m nltk.downloader punkt stopwords