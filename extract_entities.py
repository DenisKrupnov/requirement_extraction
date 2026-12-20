# src/extract_entities.py
import re

ACTORS = ['система', 'пользователь', 'администратор', 'клиент', 'сервер']
ACTIONS = [
    'обеспечивать', 'предоставлять', 'осуществлять',
    'выполнять', 'поддерживать', 'иметь возможность',
    'проверять', 'выводить', 'хранить', 'получать'
]
OBJECTS = [
    'доступ', 'отчет', 'уведомление', 'данные',
    'функция', 'интерфейс', 'заявка', 'запись', 'файл'
]

CONDITION_PATTERN = re.compile(
    r'(при\s+[а-яa-z\s]+|в\s+случае\s+[а-яa-z\s]+|если\s+[а-яa-z\s]+)',
    re.IGNORECASE
)


def extract_entities(sentence: str) -> dict:
    """Извлекает субъект, действие, объект и условие из предложения."""
    sentence_lower = sentence.lower()
    entities = {
        'actor': None,
        'action': None,
        'object': None,
        'condition': None,
    }

    for actor in ACTORS:
        if actor in sentence_lower:
            entities['actor'] = actor
            break

    for action in ACTIONS:
        if action in sentence_lower:
            entities['action'] = action
            break

    for obj in OBJECTS:
        if obj in sentence_lower:
            entities['object'] = obj
            break

    match = CONDITION_PATTERN.search(sentence_lower)
    if match:
        entities['condition'] = match.group(0).strip()

    return entities