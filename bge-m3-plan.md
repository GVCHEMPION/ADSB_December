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
Итог загрузки и конвертации пока не подтверждён.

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
