# ADSB December — цена покупателя в диалогах Авито

Модель находит в переписке покупателя с продавцом максимальную цену, которую покупатель готов заплатить за товар или услугу. Она возвращает сумму в исходном написании (`12,5к`) или `NONE`, если покупатель своей цены не назвал. Задача соревнования Авито, метрика — macro-F1.

## Как работает

Генератор извлекает из реплик покупателя кандидатов-суммы с точными границами строк. Ансамбль энкодеров оценивает кандидатов с учётом соседних реплик. Модель отказа решает, выдавать ли выбранную цену: порог подбирается отдельно для каждой категории. Ответ копируется из текста дословно, поэтому `12,5к` и `12500` — разные ответы.

## Стек

Python 3.11, PyTorch (CUDA), transformers, catboost, uv.

## Локальный запуск (Ubuntu)

```bash
git clone https://github.com/GVCHEMPION/ADSB_December.git
cd ADSB_December
uv sync
```

Положите `train.csv`, `val.csv` и `test.csv` в корень проекта. В каждой строке нужны `chat_id`, `vertical` и `payload` с JSON-массивом сообщений (`text`, `side`); в `train.csv` и `val.csv` также `target`.

Запуск базовой модели, проверка ответа и тесты:

```bash
uv run python -m src.core.baseline --final --epochs 10 --learning-rate 0.003 --output artifacts/internal_v2
uv run python -m src.core.validate_submission --test test.csv --answer artifacts/internal_v2/answer.csv
uv run python -m unittest discover -s tests -t . -q
```

Флаг `--final` включает обучение на `train.csv` без контроля и запись ответа для `test.csv`. Без него модель учится на внутреннем разбиении и ответ для test не создаётся.

Оценка качества на `val` и итоговый ответ: `artifacts/internal_v2/report.json` и `artifacts/internal_v2/answer.csv`. Веб-интерфейса нет, работа идёт из терминала.
