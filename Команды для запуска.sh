cd requirement-extraction

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
python -m nltk.downloader punkt stopwords

# Обучение и оценка
python train.py

# Обработка примера документа
python pipeline.py
