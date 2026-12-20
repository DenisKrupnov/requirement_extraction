# src/preprocess.py
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import sent_tokenize
import pymorphy2

nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)

_morph = pymorphy2.MorphAnalyzer()
_STOPWORDS = set(stopwords.words('russian'))


def clean_text(text: str) -> str:
    """Приводит текст к нижнему регистру и удаляет небуквенные символы."""
    text = text.lower()
    text = re.sub(r'[^а-яa-z0-9\s]', ' ', text)
    return text


def lemmatize(text: str) -> str:
    """Лемматизирует слова и удаляет стоп-слова."""
    words = text.split()
    lemmas = [
        _morph.parse(w)[0].normal_form
        for w in words
        if w not in _STOPWORDS and len(w) > 2
    ]
    return ' '.join(lemmas)


def split_sentences(text: str) -> list:
    """Разбивает текст на предложения (русский язык)."""
    return sent_tokenize(text, language='russian')


def preprocess_document(text: str) -> list:
    """Полный пайплайн предобработки документа."""
    sentences = split_sentences(text)
    return [lemmatize(clean_text(s)) for s in sentences]