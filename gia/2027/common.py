"""Готовые функции для экзаменационных заданий ГИА «Основы машинного перевода».

Используется только стандартная библиотека Python. Изменять файл не требуется.
"""
import csv
import json
import re
import unicodedata
from pathlib import Path
from xml.etree import ElementTree as ET

XML_LANG = '{http://www.w3.org/XML/1998/namespace}lang'
RESULTS = Path.cwd() / 'results'


# ---------------------------------------------------------------- чтение и запись
def read_csv(path):
    """Читает CSV (UTF-8, с BOM или без) в список словарей."""
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save_csv(name, rows):
    """Сохраняет список словарей в results/<name> (UTF-8 с BOM, открывается в Excel)."""
    if not rows:
        print(f'✗ {name}: таблица пуста, файл не сохранён')
        return None
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / name
    fields = list(rows[0])
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    print(f'✓ сохранено: results/{name} ({len(rows)} строк)')
    return path


def show(rows):
    """Печатает список словарей построчно."""
    if isinstance(rows, dict):
        rows = [rows]
    for row in rows:
        print(row)


def _text(el):
    return ' '.join(''.join(el.itertext()).split()) if el is not None else ''


def read_tbx(path):
    """Терминологическая база TBX → список {'id', 'en', 'ru'} (одна запись = одно понятие)."""
    rows = []
    for entry in ET.parse(path).getroot().iter('termEntry'):
        terms = {}
        for ls in entry.iter('langSet'):
            term = ls.find('.//term')
            terms[ls.get(XML_LANG)] = _text(term)
        rows.append({'id': entry.get('id', ''), 'en': terms.get('en', ''), 'ru': terms.get('ru', '')})
    return rows


def read_tmx(path):
    """Память переводов TMX → список {'id', 'source', 'target', 'prev_source'}."""
    rows = []
    for tu in ET.parse(path).getroot().iter('tu'):
        segs = {tuv.get(XML_LANG): _text(tuv.find('seg')) for tuv in tu.iter('tuv')}
        prop = tu.find("prop[@type='prev_source']")
        rows.append({'id': tu.get('tuid', ''), 'source': segs.get('en', ''),
                     'target': segs.get('ru', ''), 'prev_source': _text(prop)})
    return rows


# ---------------------------------------------------------------- сходство строк
def normalize(s):
    """NFKC, нижний регистр, без знаков препинания, одиночные пробелы."""
    s = unicodedata.normalize('NFKC', s or '').lower()
    s = ''.join(c for c in s if not unicodedata.category(c).startswith('P'))
    return ' '.join(s.split())


def distance(a, b):
    """Расстояние Левенштейна: минимальное число вставок, удалений и замен символов."""
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def lev_ratio(a, b):
    """Нормированное сходство по Левенштейну, %: (1 − d / max(|a|, |b|)) · 100."""
    if not a and not b:
        return 100.0
    return 100 * (1 - distance(a, b) / max(len(a), len(b)))


def token_sort_ratio(a, b):
    """Сходство после сортировки слов, %: не зависит от порядка слов."""
    return lev_ratio(' '.join(sorted(a.split())), ' '.join(sorted(b.split())))


def similarity(a, b):
    """Итоговая оценка сходства, %: максимум двух коэффициентов после нормализации."""
    a, b = normalize(a), normalize(b)
    return round(max(lev_ratio(a, b), token_sort_ratio(a, b)), 1)


# ---------------------------------------------------------------- самопроверка и сдача
def self_check(rows, fields, n):
    """Проверяет форму таблицы (а не правильность ответов): число строк и заполненность полей."""
    ok = isinstance(rows, list) and len(rows) == n
    print(('✓' if ok else '✗') + f' строк: {len(rows) if isinstance(rows, list) else 0} из {n}')
    if not isinstance(rows, list):
        return False
    for f in fields:
        empty = [i for i, r in enumerate(rows) if r.get(f) in (None, '')]
        if any(f not in r for r in rows):
            print(f'✗ нет поля «{f}»'); ok = False
        elif empty:
            print(f'… поле «{f}» пусто в {len(empty)} строк(ах) — проверьте, допустимо ли это')
    return ok


def is_filled(text):
    """True, если ответ написан (не пустой и не заготовка «…»)."""
    t = (text or '').strip().strip('.…').strip()
    return len(t) >= 5


def save_summary(question, data):
    """Сохраняет контрольную сводку для автоматической проверки и печатает её."""
    RESULTS.mkdir(exist_ok=True)
    payload = {'question': question, **data}
    (RESULTS / f'{question}_summary.json').write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding='utf-8')
    print('#СВОДКА# ' + json.dumps(payload, ensure_ascii=False))
    print(f'✓ сводка сохранена: results/{question}_summary.json')
