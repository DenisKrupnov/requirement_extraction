# Requirement Extraction

Система автоматического извлечения требований из русскоязычных текстовых документов.
Прототип: классификация предложений (TF-IDF + Logistic Regression) + правиловое извлечение сущностей.

## Структура

- `corpus.csv` — размеченный корпус: 100 предложений, 30 из них — требования.
- `sample_tz.txt` — пример документа для проверки пайплайна.
- `preprocess.py` — очистка, лемматизация, разбиение на предложения.
- `train.py` — обучение и оценка классификатора.
- `extract_entities.py` — извлечение сущностей (actor/action/object/condition).
- `pipeline.py` — сквозной пайплайн обработки документа.

## Установка

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python -m nltk.downloader punkt stopwords
