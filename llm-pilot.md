# Локальный LLM-пилот: выбор исходного кандидата

## Выбор моделей по источникам

Дата исследования: 9 декабря 2026 года. Первоначальный выбор
Qwen2.5-1.5B приостановлен по запросу пользователя до сравнения более
актуальных малых моделей. Его загрузка safetensors завершилась timeout;
модель не запускалась, завершённого download manifest нет.

Доступные поисковые MCP отсутствуют. Google Search вернул служебную
страницу без результатов. Проверены официальные HF-карточки,
API репозиториев и документация издателей. Страница Artificial Analysis
для Gemma 4 E2B не показала числовых независимых оценок.

| Модель | MMLU-Pro | IFEval | Условия опубликованной таблицы |
|---|---:|---:|---|
| Gemma 4 E2B | 60.0 | Не опубликован в проверенной карточке | Режим и бюджет reasoning для строки не уточнены |
| Qwen3.5-4B | 79.1 | 89.8 | Thinking |
| Qwen3.5-2B | 66.5 | 78.6 | Thinking |
| Qwen3-4B-Instruct-2507 | 69.6 | 83.4 | Non-thinking |

Это self-reported результаты издателей исходных моделей.
Они не измеряют извлечение точной строки цены, JSON-валидность или
русскоязычный диалоговый торг. Thinking-оценки не переносятся напрямую
на наш короткий non-thinking ответ. Сравнение BFCL v3 с v4 исключено.
Качество выбранных GGUF-квантов этими таблицами не подтверждается.

Источники:

- https://huggingface.co/google/gemma-4-E2B-it
- https://ai.google.dev/gemma/docs/core/model_card_4
- https://huggingface.co/Qwen/Qwen3.5-4B
- https://huggingface.co/Qwen/Qwen3.5-2B
- https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507
- https://artificialanalysis.ai/models/gemma-4-e2b

Первый локальный пилот — **Gemma 4 E2B**, с учётом приоритета пользователя.
Официальный Google QAT text-only GGUF:

- репозиторий: `google/gemma-4-E2B-it-qat-q4_0-gguf`;
- revision: `675cff42a74c774d6cb76f76d8eacb49b48c9b93`;
- файл: `gemma-4-E2B_q4_0-it.gguf`;
- размер: **3 349 516 256 байт**;
- SHA-256: `fa401b55b07ee70a54c6dae3903c783a6e65064312529ea57175cb5f8dec6634`;
- лицензия: Apache-2.0; HF API указывает `gated: false`;
- мультимодальный `mmproj` не скачивается: задача текстовая.

Полный BF16 checkpoint Gemma 4 E2B занимает около 10.25 ГБ:
«эффективные 2B» не определяют размер весов.

Следующий кандидат для отдельного контроля —
[ggml-org/Qwen3.5-4B-GGUF](https://huggingface.co/ggml-org/Qwen3.5-4B-GGUF).
Это конвертация издателя llama.cpp, с прямой ссылкой на исходную Qwen-модель:

- revision: `8d43d974efc48399cb58957ad49c8b26bf5a109c`;
- файл: `Qwen3.5-4B-Q4_K_M.gguf`, **3 032 091 584 байт**;
- SHA-256: `217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14`;
- лицензия: Apache-2.0; веса контроля пока не скачивались.

Оба текстовых GGUF меньше пользовательского порога 4 ГБ.

## Runtime: llama.cpp в Docker

Пользователь явно выбрал Docker + llama.cpp. Native Transformers
для генерации в этом пилоте не используется; окружение Python не обновляется.

Docker Desktop доступен, Engine 29.7.2, Linux/WSL2.
На машине уже есть официальный CUDA-образ, новая установка не нужна:

```text
ghcr.io/ggml-org/llama.cpp@sha256:f74f5805191a8030bff26e2a7890d737fc2b5d0931220c953d25e1b7d7613ef5
```

Labels указывают официальный исходник `https://github.com/ggml-org/llama.cpp`,
revision `d775b8967a46d8beb110d444aa3b8938179e0dd8`, build `b10573`.
Запуски этого digest с `--pull never --version` и `--list-devices`
завершились с exit 0. CUDA видит RTX 3080 Ti Laptop GPU, 16 383 MiB.
Это подтверждает доступ к GPU; загрузка Gemma ещё требует отдельного smoke.

Сервер запущен на `127.0.0.1:8087`, модель монтируется read-only.
Публикация порта на всех интерфейсах, privileged-контейнер и Docker socket
не используются. Одна модель и один владелец GPU-прогона.
Inference идёт только через localhost HTTP.

Настройки: alias `adsb-extractor`, `--reasoning off`, Jinja chat template,
`--ctx-size 32768`, `--parallel 4`, GPU offload 99 слоёв.
Для запроса используются `temperature: 0`, `max_tokens: 96`, seed 2841.
Образ закреплён по digest; `latest` не подтягивается.

Доступ защищён API-ключом из локального gitignored-файла
`artifacts/llm_setup/server_api_key.txt`. Ключ не выводится в лог и план.
Файл смонтирован read-only через `--api-key-file`, CORS ограничен
`http://127.0.0.1:8087`. Без ключа `/v1/models` возвращает 401,
с ключом подтверждён alias `adsb-extractor`; `/health` возвращает `ok`.
Runtime manifest: `artifacts/llm_setup/runtime_manifest.json`.
Секрет записывается с LF: CRLF добавляет лишний символ при чтении Linux-сервером.

API проверен по README именно закреплённого commit:
https://github.com/ggml-org/llama.cpp/blob/d775b8967a46d8beb110d444aa3b8938179e0dd8/tools/server/README.md

`/apply-template` и `/tokenize` измеряют реальный prompt.
`/v1/chat/completions` получает JSON schema через
`response_format: {type: "json_object", schema: ...}`.
Ограничение грамматики не доказывает правильность семантического выбора.

## Протокол до первого запуска

512 очищенных train-диалогов: по 128 на вертикаль, детерминированно по
хешу группы с солью `llm-sgr-pilot-v1:`. Повторные группы исключаются.
Отбор не использует target. До inference фиксируются ID, source/data/model
hashes, runtime manifest, prompt и параметры.

Во вход LLM передаются исходные сообщения, роли и список исходных
buyer-кандидатов с ID и координатами. `target` не передаётся.
Запросы больше 4096 токенов и диалоги с более чем 64 кандидатами
не усекаются; для них сохраняется ответ v2 с явной причиной пропуска.

Один вызов без retries и длинных рассуждений. Схема решения:

```json
{"kind":"budget","candidate_id":"c3","message":2}
```

Допустим `NONE` с kind `none` и message `null`.
Программа проверяет ID, роль, координаты и буквальный исходный срез.
Финальную строку цены вырезает программа; LLM не генерирует её значение.
Невалидный ответ сохраняет v2. Сетевые ошибки останавливают прогон.

Все 512 диалогов остаются в оценке, включая случаи согласия моделей.
Запросы без buyer-кандидатов пропускаются с явной причиной `no_candidates`:
при таком списке модель по определению не может выбрать исходную цену.
Для остальных диалогов выполняется один вызов, кроме заранее заданных
пропусков по лимиту кандидатов и токенов.
Основной фиксированный маршрут заменяет v2 только для Services
или при расхождении старых sparse и localNN прогнозов.
Вариант с заменой на всех 512 — отдельная диагностика.
Подбор маршрута и prompt по результатам пилота исключён.

Отчёт: exact-match macro-F1 v2, основного маршрута и диагностики;
парный групповой 99%-интервал по 5000 выборкам; исправленные и испорченные
ответы; invalid/skip rate и фактическая доля вызовов маршрута.

## Проверки и ограничения

Пилот — screening, его результат не разрешает новую отправку.
Даже положительный результат требует отдельной более широкой проверки
на train перед единственной оценкой val. Val и test этот runner не читает
для оценки. Существующая очистка train учитывает пересечение с val.

Требуются тесты JSON schema и межполевых проверок, target-независимости
prompt и отбора, точного восстановления цены, fallback, маршрутизации,
целостности кэшей и отказа от перезаписи артефактов.
Python-комментарии не добавляются. Полный suite запускается после сведения
всех изменений, перед реальным пилотом.

Первые две отправки сохраняются.

До реального пилота прошли 231 тест, `check_no_comments.py` и
`git diff --check`. Лог: `artifacts/llm_setup/tests.log`, exit 0.
Проверены pairing всех 19 859 OOF-строк и target-независимость prompt
для выбранных 512 диалогов; 201 диалог не содержит кандидатов,
159 диалогов попали в маршрут Services/disagreement.
Доказательства: `artifacts/llm_setup/pilot_preflight.json`,
`recon_alignment_fixed.log`, exit 0.

Живой Docker smoke проверил `/apply-template`, `/tokenize`,
авторизацию и schema-constrained генерацию.
Четыре сгенерированных JSON прошли межполевую проверку;
ещё один пример без кандидатов корректно пропущен.
Семантически правильны 4 из 5 синтетических примеров:
Gemma ошибочно выбрала сумму скидки как цену покупки.
Это подтверждает необходимость проверки качества отдельно от формата.
Prompt после smoke не менялся.
Доказательства: `artifacts/llm_setup/smoke_report.json`, `smoke.log`, exit 0.

Команда реального пилота:

```powershell
$env:ADSB_LLM_API_KEY_FILE = (Resolve-Path 'artifacts/llm_setup/server_api_key.txt').Path
.venv\Scripts\python.exe llm_pilot.py --runtime-manifest artifacts/llm_setup/runtime_manifest.json
```
