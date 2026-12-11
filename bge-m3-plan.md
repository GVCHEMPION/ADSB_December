# BGE-M3: проверка происхождения и следующий технический этап

## Разрешение и контроль

GPU снова разрешён пользователем.
Сначала завершается ранее отложенный audit listwise/nested,
он единолично владеет GPU. Параллельная работа — только read-only research.
После audit допускается технический smoke следующего сильного энкодера.
Число попыток: использованы три из шести, осталось три.
Файл v4 и его audit сохраняются.
Автоматическая загрузка запрещена.

Контроль CV: v4 macro-F1 0.8442515837449429.
Все результаты показывают macro и Goods/Realty/Services/Transport.
Новый протокол CV фиксируется только после успешного технического smoke.
Smoke не использует val, evaluation-метрики или подбор по F1.

## Подтверждённое окружение

Python-пакеты уже установлены:

- torch 2.10.0+cu126;
- transformers 4.57.6;
- huggingface-hub 0.36.2;
- safetensors 0.8.0;
- tokenizers 0.22.2.

Новых зависимостей пока не требуется.
Свободное место на диске при проверке: 100850618368 байт.
GPU по read-only hardware metadata: RTX 3080 Ti Laptop, 16384 MiB.
Реальный запас VRAM и пригодность полного fine-tuning пока не измерены.

## Официальный источник и pinned revision

Модель: <https://huggingface.co/BAAI/bge-m3>.
Revision: `5617a9f61b028005a4858fdac845db406aefb181`.
Лицензия MIT, paper: <https://arxiv.org/abs/2402.03216>.
Конфигурация: XLMRobertaModel, hidden size 1024, 24 слоя,
16 attention heads, vocab 250002, max_position_embeddings 8194.
Remote Python-код и auto_map не требуются.
Локальная загрузка должна использовать trust_remote_code=False.

Минимальная загрузка:

| Файл | Байты |
|---|---:|
| pytorch_model.bin | 2271145830 |
| tokenizer.json | 17098108 |
| sentencepiece.bpe.model | 5069051 |
| config.json | 687 |
| tokenizer_config.json | 444 |
| special_tokens_map.json | 964 |
| Всего | 2293315084 |

SHA-256 исходных LFS objects:

- pytorch_model.bin:
  `b5e0ce3470abf5ef3831aa1bd5553b486803e83251590ab7ff35a117cf6aad38`;
- tokenizer.json:
  `21106b6d7dab2952c1d496fb21d5dc9db75c28ed361a05f5020bbba27810dd08`;
- sentencepiece.bpe.model:
  `cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865`.

ONNX, sparse/colbert heads, изображения и дубли весов не загружаются.
Объём одной модели меньше разрешённых ранее 4 GB.

## Выявленное ограничение формата

В указанной официальной revision нет safetensors-весов.
Доступен pytorch_model.bin, основанный на pickle.
Сканы HF/JFrog/VT не являются гарантией безопасности.
Хеш проверяет целостность; происхождение устанавливается отдельно.

Предлагаемый путь требует решения пользователя до скачивания/чтения bin:

1. Скачать только pinned официальные файлы и проверить их хеши.
2. На CPU открыть веса через torch.load(weights_only=True).
3. Не добавлять safe globals и не использовать weights_only=False.
4. При неподдерживаемом объекте прекратить работу.
5. Преобразовать обычный tensor state_dict в локальный safetensors,
   сохранив хеш исходника, конверта и конфигурации.
6. Smoke/CV загружают только проверенный локальный safetensors.

Альтернатива — другой энкодер с исходно опубликованным safetensors.
Пользователь выбрал «Конвертировать BGE-M3 (Recommended)».
Разрешены pinned загрузка, проверка хешей и строгая CPU-конвертация.
Небезопасный fallback и добавление safe globals запрещены.
Реальный запуск `bge_setup.py` выполняется с `CUDA_VISIBLE_DEVICES=-1`,
`OMP_NUM_THREADS=4`, `MKL_NUM_THREADS=4`.
Лог: `artifacts/stronger_encoder_setup/download_convert.log`.
Focused-проверка подготовки: `python -m unittest test_bge_setup -q`,
11 тестов OK; `python check_no_comments.py` и `git diff --check`, exit 0.
Загрузка и конвертация завершены, exit 0. Повторный запуск
`python bge_setup.py --verify-only` прошёл, exit 0.
Сетевые read timeout были восстановлены штатным resume; новых пакетов нет.
Конвертация проверила полное равенство ключей, форм, типов и значений тензоров.

- SHA манифеста:
  `a8766ea8caf27938dbbe42e67a6275818a270644edee2067506b13a15345b226`;
- `model.safetensors`: 2271064456 байт;
- SHA весов:
  `993b2248881724788dcab8c644a91dfd63584b6e5604ff2037cb5541e1e38e7e`.

GPU-совместимость и ресурсный режим пока не проверены.

Повторная проверка подготовки усилена после read-only аудита:
активные config/tokenizer-файлы сверяются с compiled-in официальными
pinned-хешами, затем с локальным манифестом.
Идентичность исходного конвертера сохранена в манифесте как история конвертации.
Обновление проверяющего кода не требует изменения весов или старого манифеста.
После исправления 13 focused-тестов подготовки прошли;
реальный `bge_setup.py --verify-only` завершился с exit 0.
SHA манифеста и весов остались прежними.

Драйвер `bge_smoke.py` сведён в родительскую ветку.
Совместные focused-проверки подготовки и smoke:
`python -m unittest test_bge_setup test_bge_smoke -q`, 26 тестов OK;
comment-check и diff-check прошли, exit 0.
Реальный GPU-smoke запущен с offline-флагами HF/Transformers.
Отчёт: `artifacts/stronger_encoder_setup/smoke.json`,
лог: `artifacts/stronger_encoder_setup/smoke.log`.
Исход результата пока не подтверждён.

Первый GPU-smoke завершился с exit 1 из-за reserved VRAM.
Оба профиля выполнили два optimizer steps без OOM:

| Microbatch | Accumulation | Allocated GiB | Reserved GiB | Лимит GiB |
|---|---:|---:|---:|---:|
| 8 | 4 | 13.754206 | 14.839844 | 12.799494 |
| 4 | 8 | 12.245629 | 13.683594 | 12.799494 |

Маркерные входы прошли: 32 кандидата, 256 токенов, fallback 0.
Строгая загрузка и finite loss/gradients прошли.
Отказ произошёл только на ресурсном допуске; отчёт сохраняется неизменным.
SHA отказного отчёта:
`04bb1055178cc8161bb0a78396ad9413623f9b98994a106117761b7222ce2c6f`.
Повторная проверка манифеста после отказа прошла с exit 0.

До нового smoke зафиксирован один ресурсный вариант:
FP32 full fine-tuning, gradient checkpointing с `use_reentrant=False`,
microbatch 4, accumulation 8, прежний лимит и два optimizer steps.
Новый отчёт — `artifacts/stronger_encoder_setup/smoke_checkpointing.json`.
Старый отчёт не перезаписывается. Настройка по F1 отсутствует.

Техническая ресурсная лестница фиксирована до запуска: FP32 full fine-tuning,
AdamW `foreach=False`, microbatch 8 с accumulation 4;
при OOM или превышении лимита — свежая модель, microbatch 4 с accumulation 8.
Оба режима имеют effective batch 32 и два optimizer steps.
Предел каждого профиля: минимум 80% всей VRAM и 90% свободной VRAM
перед загрузкой модели; проверяются allocated и reserved peaks.
При отказе обоих профилей CV не запускается.

Родитель отдельно сверил публичные метаданные pinned revision:
<https://huggingface.co/api/models/BAAI/bge-m3/revision/5617a9f61b028005a4858fdac845db406aefb181?blobs=true>.
Размеры, LFS-хеши, архитектура, лицензия и отсутствие safetensors совпали.

## Завершение отложенного GPU-аудита

Оба старых эксперимента проверены одной последовательной GPU-задачей,
exit 0: 75 моделей L и 100 моделей N.
Измеренный max abs deviation для всех encoder/base reload равен 0.0.
CB/head вероятности, OOF, fit-only normalization, пороги,
прогнозы, метрики, 99% интервалы и допуски совпали точно.
Оба кандидата по-прежнему отвергнуты.

Артефакты:

- `artifacts/listwise/cv/audit.json`,
  SHA `a75e28c9e7b8ab46990f177d288acdb40b5ae78278fb320eb435b74497c9fe35`;
- `artifacts/nested_base/cv/audit.json`,
  SHA `04e004df90882e41164d2cd7020179a22e58894595e37535222305b0a14d2383`;
- `artifacts/reserve_setup/listwise_independent_audit.log`;
- `artifacts/reserve_setup/nested_independent_audit.log`.

GPU-аудит завершён, конкурирующих GPU-задач от родителя нет.

## Документация и будущий smoke

Context7 сверил download API huggingface-hub 0.36.2 с полным commit hash,
Transformers 4.57.x local_files_only и загрузку XLMRobertaModel,
PyTorch 2.10 weights_only restricted unpickler.
Факты Transformers дополнительно проверены по установленным исходникам 4.57.6.

После разрешения формата и завершения GPU-аудита smoke проверяет:

- отсутствие неожиданного Python-кода/ключей state_dict;
- корректность PriceModel CLS+marker адаптации;
- атомарность двух PRICE markers и ровно один marker во входе;
- token_type_ids, shape, finite logits/loss/gradients;
- реальный peak VRAM с backward и первым optimizer step;
- неизменность файлов предобученных весов.

Обучение CV, число microbatch/accumulation и precision до smoke не объявлены.
Выбор ресурсной конфигурации основывается только на VRAM/совместимости.

## Успешный smoke и фиксированный CV-протокол

Повтор с checkpointing завершён с exit 0.
Отчёт `artifacts/stronger_encoder_setup/smoke_checkpointing.json`:
allocated 13149692416, reserved 13493075968, cap 13743475916 байт.
Два optimizer steps, finite loss/gradients, пустые loading-info ошибки,
marker ids 250002/250003, fallback 0, веса проверены после выполнения.

Следующий протокол фиксируется до обучения и наблюдения F1:

- Только новый LLM-tag энкодер BGE-M3; existing PriceModel CLS+marker.
- Исходные LLM-теги, legacy fallback, candidate spans, max_length 256,
  suffix budget и fit-строки исходного BCE-протокола сохраняются.
  Отдельного исключения missing-gold строк нет.
- 5 исходных outer folds `round2.outer_split`, seed 2841 + fold.
- 3 эпохи, candidate BCE, FP32 full fine-tuning, gradient checkpointing
  `use_reentrant=False`, `use_cache=False`.
- Effective batch 32: shuffled candidate groups of 32, microbatch 4,
  accumulation до восьми; последний неполный effective batch нормируется
  по своему фактическому размеру. Один optimizer step на effective batch.
- AdamW `foreach=False`, encoder LR 2e-5, head LR 3e-4,
  weight_decay 0.01, clip_norm 1.0; без scheduler, AMP и подбора эпох.
- Inference batch 4, sigmoid scores, порядок кандидатов сохраняется.
- Кэшированные sparse/legacy scores и 131-column matrix исходной цепочки
  переиспользуются; меняется только LLM encoder slot.
- Калибровочная часть: прежние 3-way body OOF и chain crossfit,
  10 CatBoost и 4 heads на outer fold, прежние fit-only thresholds.
- Evaluation-группы полностью изолированы от обучения и настройки.
- Новый каталог `artifacts/bge_m3/cv`, старые модели и отчёты неизменны.
  План, хеши входов/исходников/контроля/smoke фиксируются до fold 0.
- Сохраняются 5 encoder checkpoints, 50 CB, 20 heads,
  сырые calibration/evaluation vectors, fit group bindings,
  131-column matrix digests и downstream evidence для независимого аудита.

Train-допуск: macro строго выше v4 0.8442515837449429,
нижняя граница paired grouped 99% bootstrap / 5000 выше нуля,
улучшение минимум 3/5 folds, pooled падение любой категории ≤0.02.
Отчёт включает macro и Goods/Realty/Services/Transport.
При отказе val/test/final-fit не запускаются.
При успехе сначала независимый аудит; отдельный frozen final adapter
и одна val-проверка требуют последующего этапа.
Допуск val: macro строго выше 0.8452558064824605 и падение категории ≤0.02.
Повторный подбор по val запрещён; автоматическая отправка запрещена.
Адаптивная серия экспериментов не даёт familywise гарантии 99%.

Ресурсный риск: smoke короткий; запас reserved до cap около 239 MiB.
При реальном OOM или дрейфе весов запуск останавливается.
Precision, batch, epochs и thresholds не меняются в ходе CV.

До запуска выполнен read-only code review обеих реализаций.
Утечек evaluation в fit/calibration, ошибок 131-column matrix,
инвентаря 75 моделей и семантики научного отказа не найдено.
Перед запуском устраняются замечания по освобождению gradient buffers,
локальной фиксации optimizer settings и provenance smoke/исходников.
`bge-m3-plan.md` после фиксации CV-плана не редактируется до завершения прогона.
Оперативный статус хранится в `experiment-plan.md`.
