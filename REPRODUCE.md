# Как повторить решение

Все команды выполняются из корня проекта после `uv sync` (Python 3.11). Данные соревнования и результаты обучения хранятся локально. Для нового набора диалогов начните с [обучения базовой модели](#baseline).

## Финальный ответ из сохранённых оценок

Для этого расчёта нужны три файла. Возьмите исходный `test.csv` у организаторов и два `scores.json` из локальной копии эксперимента. В открытом репозитории оценок нет. Сохраните исходные имена, кодировку и переводы строк:

```text
test.csv
artifacts/submission_v6_verify_all/scores.json
artifacts/submission_v7_union/scores.json
```

```bash
uv run python -m src.tools.replay_v7
```

Команда сверяет SHA-256 входов и порядок диалогов, заново извлекает суммы, применяет правила торга и проверяет каждую цену по репликам покупателя. Веса, Docker, GPU и готовый ответ для этого шага не требуются. Модели уже оценили кандидатов в двух входных файлах.

Результат: `artifacts/replay_v7/answer.csv`, 3349 строк данных, SHA-256 `8b16a998109500f08e0a999973057d1c00eb9bf64a8e944a6cb5e31364ae1515`. При повторном запуске расчёт выполняется заново. Если в каталоге лежит другой ответ, команда остановится и сохранит этот файл.

## Baseline

Из трёх CSV можно обучить базовую модель с нуля. Это самостоятельный запуск без сохранённых оценок ансамбля. Положите в корень `train.csv`, `val.csv` и `test.csv`. Нужны столбцы `chat_id`, `vertical` и `payload`. В `payload` хранится JSON-массив сообщений с полями `text` и `side` (`false` у покупателя). Для обучения и проверки добавьте `target` с исходным текстом цены или `NONE`.

```bash
uv run python -m src.core.baseline --final --epochs 10 --learning-rate 0.003 --output artifacts/baseline_demo
uv run python -m src.core.validate_submission --test test.csv --answer artifacts/baseline_demo/answer.csv
```

Модель обучается на `fit` и `control`, подбирает пороги на `tune` и оценивается на `val.csv`. В `artifacts/baseline_demo/` появятся `report.json`, `model.pt` и `answer.csv`. Повторное обучение перезаписывает этот каталог вывода. На исходных данных команда воспроизводит базовый ответ v1.

## Откуда берутся оценки ансамбля

Это порядок сборки [финального решения](SOLUTION.md). Только CSV для полного обучения v7 на текущей версии кода недостаточно. Часть этапов сверяет хеши конкретных предыдущих запусков. Перед повтором сохраните исходные артефакты и работайте в отдельной копии.

1. **Подготовить кандидатов и признаки.** Очистить обучающие диалоги, сгруппировать дубли, зафиксировать пять внешних разбиений. Получить оценки базовой модели и энкодеров, признаки из локальной разметки Qwen через llama.cpp в Docker и результаты BGE-M3. Для финальной выборки нужны в том числе `artifacts/bge_m3_final/encoder_fit.json`, `encoder_tune.json` и `fit_report.json`. Их состав проверяет [sixth_fit](src/stages/sixth_fit.py).
2. **Собрать основу v6.** Обучить Kasya, Kasya с дополнительной задачей и RuModernBERT Base. Объединить их с BGE-M3, получить оценки CatBoost и верификаторов по отложенным группам. [verify_all](src/models/verify_all.py) использует `multi_4_stack` и `service_trio`. После проверки пяти фолдов идут `src.stages.sixth_fit`, `src.stages.sixth_check fit` и `src.stages.sixth_check audit`. Для валидации понадобился отдельный шаг восстановления, описанный ниже. `src.stages.sixth_candidate` создаёт первый `scores.json`; запуск с `--audit` проверяет его.
3. **Собрать второй прогноз.** К пяти моделям с RoSBERTa добавить [экспертов по категориям](src/pipeline/vertical_experts.py). Для каждого фолда нужны `verify_all` и `vertical_four` в `artifacts/encoder_sweep/`. Модули `src.stages.seven_joint` и `src.stages.seven_union` рассчитывают `seven_average_smooth` и `seven_union_both`. После проверки запустить `src.stages.seven_fit`, `src.stages.seven_final`, затем `src.stages.seven_candidate` для создания и повторно для аудита второго `scores.json`.
4. **Выбрать финальные суммы.** Два файла оценок готовы для `src.tools.replay_v7`. Для исследования качества на пяти фолдах использовались также `src.stages.seven_raise`, `src.stages.seven_overlay` и `src.stages.seven_risk`.

### Как получили входы для пяти фолдов

После расчёта оценок энкодеров в `src.pipeline.sweep_gpu` использовали две ветки:

| Ветка | Последовательность модулей и аргументов | Результат в `artifacts/encoder_sweep/` |
|---|---|---|
| Четыре энкодера | `src.encoders.multi_encoder 4`, `src.pipeline.service_verify --trio`, `src.models.verify_all` | `verify_all/` |
| Пять энкодеров | `src.encoders.multi_encoder 5`, `src.pipeline.service_verify --count 5`, `src.pipeline.service_roles`, `src.pipeline.vertical_experts` | `vertical_four/` |

### Где нужны исторические файлы

Все указанные модули запускаются как `uv run python -m имя.модуля`. Порядок выше описывает зависимости, автоматической пересборки всей истории из CSV нет:

- [sweep_trial.protected](src/pipeline/sweep_trial.py) сверяет прошлые ответы с манифестом `artifacts/bge_final_setup/answer_hashes_before_final.json`. [sixth_candidate](src/stages/sixth_candidate.py) также проверяет прогнозы и отчёты предыдущих этапов.
- [Проверка разметки](src/llm/llm_pilot.py) читает модель GGUF и манифесты по путям из `runtime_actual`. В локальной копии есть абсолютные пути. При переносе полного эксперимента на другую машину проверьте их доступность и хеши исходников, включая переводы строк. Короткий расчёт из двух `scores.json` от этих путей не зависит.
- В v6 для `val` сначала зафиксировали `artifacts/sixth_fit/val_started.json`. После прерывания [sixth_val_recovery](src/stages/sixth_val_recovery.py) сохранил прогнозы в `val_predictions.json` и сверил их с разметкой. Обычный `sixth_check val` этих прогнозов отдельным файлом не сохраняет. Для повтора с готовыми оценками оставьте исходный `sixth_fit` без изменений.
- [seven_final](src/stages/seven_final.py) сравнивает расчёт на GPU с `artifacts/seven_fit/val.json` и `val_predictions.json`. Эти два файла записывала версия `seven_final.py` из коммита `75397e5`. Нынешняя версия ожидает готовые файлы.
- Полный аудит включает проверку разметки, исходников и весов. В копии с готовыми входами вплоть до `submission_v7_union/audit.json` и `encoder_sweep/seven_overlay.json` нужны два последовательных запуска `src.stages.seven_raise_candidate`, затем два запуска `src.stages.seven_risk_candidate`. Первый создаёт ответ и отчёт, второй сверяет их и пишет `audit.json`. Каталоги `artifacts/submission_v7_raise` и `artifacts/submission_v7_risk` перед первой сборкой должны отсутствовать. Существующие аудиты защищены от перезаписи.

## Тесты

```bash
uv run python -m unittest discover -s tests -t . -q
```

Два интеграционных теста используют локальный токенизатор и веса. Без этих файлов они пропускаются.
