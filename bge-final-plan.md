# Обновление кандидата четвёртой попытки: BGE-M3

## Разрешение и контроль

Пользователь: «Окей, добивай и обнови v4».
Старый `artifacts/submission_v4_candidate/` остаётся неизменным.
Новый локальный кандидат: `artifacts/submission_v4_bge_candidate/answer.csv`.
Это обновлённый вариант для ручной попытки 4 из 6.
Использованы три попытки; автоматической загрузки нет.

BGE-M3 CV прошёл независимый аудит 75 моделей:
macro 0.8611747971250543, Goods 0.921996879875195,
Realty 0.8792270531400966, Services 0.7195325542570952,
Transport 0.9239427012278308. Прирост macro к v4 +0.01692321338011138,
99% интервал [+0.007814724699308589; +0.026145070375770022].
Старый CV-протокол `bge-m3-plan.md` и его источники не меняются.

## Один финальный fit

- Новые модули, каталог `artifacts/bge_m3_final`.
- Исходный `baseline.partition`: encoder fit = fit + control,
  tune остаётся изолированным. Все group guards сохраняются.
- Encoder: прежний BGE-M3 candidate BCE, три эпохи, seed 2841,
  FP32, microbatch 4 / effective batch 32, checkpointing nonreentrant,
  max_length 256, те же LR/AdamW/weight decay/clip и LLM-tag входы.
- Без новых оптимизаций, precision-вариантов, ансамблей и подбора.
- Sparse и legacy tune scores — проверенные кэши исходного final pipeline.
  Меняется только LLM encoder slot матрицы 131.
- На tune: прежние 3-way body OOF и chain crossfit,
  10 CatBoost и 4 rejection heads, пороги только whole-chain OOF.
- Сохраняются encoder checkpoint, fit identities/groups, history,
  исходные tune vectors и matrix digest, все 14 downstream models
  и совместимые с chain_final fit_data/fit_frame.
- План, источники, модели, аннотации, старые ответы и CV-аудит
  привязываются хешами до обучения.
- Независимый fit-аудит обязателен до val:
  neural tune replay, fit identities, все 15 моделей,
  OOF/нормализация/пороги и отсутствие val/test prediction.

Независимый TEMP-аудитор создаёт `artifacts/bge_m3_final/fit_audit.json`.
Минимальные поля имеют плоскую структуру:
`verified=true`, `fit_report_sha256`, `models_checked=15`,
`encoder_max_abs` в диапазоне [0; 1e-6], `val_evaluated=false`,
`test_predictions_generated=false`.
CV-аудит с вложенным `evidence` не заменяет этот fit-аудит.
До появления такого файла val не запускается.
Протокол fit — `bge-m3-final-v1`, отдельный протокол release —
`bge-m3-final-release-v1`; стадии связаны хешами fit-плана,
fit-отчёта, моделей, исходников и fit-аудита.

## Единственная val-проверка

Новые val-результаты создаются только после fit-аудита.
Граница one-shot фиксируется `val_started.json` до нового inference/метрик.
Повторная val-команда при наличии marker запрещена.
Используются прежние frozen внешние аннотации и source-bound raw rows.
Золотая разметка присоединяется только для оценки сохранённых предсказаний.
Никакого обучения, подбора порогов или коррекции после val.

Контроль — старый v4 `artifacts/chain_final/val_report.json`.
Допуск: macro строго выше 0.8452558064824605,
падение F1 любой категории относительно v4 не больше 0.02.
Отчёт показывает macro и Goods/Realty/Services/Transport.
При отказе старый v4 сохраняет статус release-кандидата;
новые test predictions и CSV не создаются.

## Обновлённый файл и независимый аудит

При val-pass один inference test с frozen encoder/body/head/thresholds.
Ответы сохраняют точные исходные buyer-span строки либо NONE.
Только новый каталог `artifacts/submission_v4_bge_candidate`.
Имена/порядок 3349 строк, формат, идентификаторы и source spans
проверяются существующим валидатором.
Независимый release-аудит воспроизводит val/test probabilities,
матрицы, BODY/head predictions, метрики, CSV и сравнение со старым v4.
Проверяются неизменность всех прежних ответов и отсутствие загрузки.

После успешного аудита пользователю сообщается новый файл
для ручной попытки №4. Старые файлы, их аудиты и история сохраняются.
Платформенный прирост до ручной отправки не подтверждён.
