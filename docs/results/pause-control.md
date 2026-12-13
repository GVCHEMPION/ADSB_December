# Внешняя пауза текущего CV

Подготовка разрешена пользователем. Реальный CV не приостанавливался.
Команды pause/resume выполняются только после отдельной команды пользователя.
Код обучения, frozen-протокол и его источники не меняются.

## Проверенное состояние

- Microsoft Sysinternals PsSuspend 1.09, portable x64.
- Источник: <https://download.sysinternals.com/files/PSTools.zip>.
- Документация: <https://learn.microsoft.com/en-us/sysinternals/downloads/pssuspend>.
- Файл: `artifacts/pause_control/pssuspend64.exe`.
- SHA-256: `09f76ced3e479fbfbbddb7cbe002c32011eda9f8cb7d60d8a3aa04b51cff3ffa`.
- Подпись Microsoft Corporation: Valid; версия 1.09.
- Новых Python-зависимостей и установочных скриптов нет.

Контроллер `src.tools.pause_control` имеет команды prepare/status/pause/resume.
Prepare записал `artifacts/pause_control/target.json`:
native worker PID 26492, launcher PID 30976.
PID действителен только вместе с сохранёнными CreationDate,
ExecutablePath и CommandLine. Перед действием они сверяются повторно.
Если worker завершился или identity изменилась, действие запрещено.
При неоднозначном discovery подготовка завершается отказом.

## После явной команды пользователя

Сначала проверить identity:

```powershell
.venv\Scripts\python.exe src.tools.pause_control status
```

Для подготовленной identity:

```powershell
.venv\Scripts\python.exe src.tools.pause_control pause --confirm-pid 26492
.venv\Scripts\python.exe src.tools.pause_control resume --confirm-pid 26492
```

Каждое действие перепроверяет binary hash, подпись, версию и identity.
Нет массового управления по имени python.exe, автоматической паузы,
повторов или fallback к недокументированным Windows API.
Результат действия сохраняется в `artifacts/pause_control/actions.jsonl`.
Status сообщает наличие identity и последнюю команду;
он не доказывает состояние CUDA или фактическую остановку всех GPU-ядер.

## Реальная проверка

Отдельный native CPU-процесс с heartbeat был приостановлен и продолжен:
оба вызова PsSuspend exit 0, heartbeat остановился и возобновился.
Отчёт: `artifacts/pause_control/isolated_native_cpu_test.json`.
Тестовый процесс после проверки завершён; CV не затронут.

Первый тест специально выявил ловушку Windows venv launcher:
приостановка PID launcher не останавливает дочерний worker.
Отказной отчёт сохранён в `artifacts/pause_control/isolated_cpu_test.json`.
Контроллер выбирает native leaf с подтверждённой связью с venv launcher.
Оставшихся тестовых heartbeat-процессов после очистки не найдено.

## Пауза прогона новых энкодеров

13 декабря 2026 в 05:00 МСК по команде пользователя привязан
native worker PID 77372 (`-u src.pipeline.sweep_gpu --bf16 --models rosberta`,
launcher 48744), прежняя привязка сохранена как
`target_20261211_closed.json`. `prepare` и `status` прошли.
Выполнена одна bound pause PID 77372, exit 0,
stdout `Process 77372 suspended.`; запись в `actions.jsonl`.
Проверка после паузы: прирост процессорного времени 0 за 8 секунд,
загрузка GPU 0%, видеопамять занята 13.7 ГБ.
`status` сообщает `identity-present` и не различает
приостановленный процесс, поэтому факт паузы подтверждён
счётчиками CPU и GPU. Незавершённый фолд 1 RoSBERTa переживёт
только сохранение CUDA-контекста; готовый `fold_0` на диске.
Resume без отдельной команды пользователя не выполняется.

## Ограничения

По отдельной команде пользователя настроена пауза после четвёртого fold.
Поминутная автоматизация удалена. `watch_fold_pause.ps1` ожидает
файловое событие сохранения `fold_3/fold.json`, проверяет inventory и 15 файлов,
затем вызывает одну bound pause и завершается.
SelfTest проверил real-shaped path→SHA, partial JSON, отсутствие моделей,
path escape, очередь файловых событий и mock-pause; exit 0.
Реальный watcher запущен, receipt state=armed.
Watcher завершил работу 12 декабря 2026 в 02:50:29 МСК, exit 0.
После сохранения четвёртого fold выполнена одна успешная pause PID 26492.
`actions.jsonl`: returncode=0, stdout `Process 26492 suspended.`.
Receipt теперь state=paused, pause_pending=false.
Все 15 файлов моделей четвёртого fold проверены.
Без отдельной команды пользователя resume не выполняется.
Пользователь дал команду «Продолжай».
12 декабря 2026 в 15:21:46 МСК выполнен bound resume PID 26492,
exit 0, stdout `Process 26492 resumed.`; запись сохранена в actions.jsonl.
Автоматический watcher завершён ранее и повторную pause не выполняет.
Лог: `artifacts/pause_control/fold_pause_watch.log`.
Текущее состояние: `artifacts/pause_control/fold_pause_watch.json`.

Контроль settled-состояния: 38 focused-тестов OK,
comment-check и diff-check прошли, exit 0.
Реальные prepare/status прошли, native worker identity совпала.
`actions.jsonl` отсутствует: pause/resume реальному CV не посылались.
Хеши всех frozen BGE-исходников и `bge-m3-plan.md` совпали с CV-планом.

- Пауза оставляет RAM и VRAM занятыми. GPU-память не освобождается.
- Надёжность продолжения именно CUDA-прогона не проверялась.
  Сон, перезагрузка или сброс драйвера могут уничтожить контекст.
- Между проверкой identity и вызовом утилиты остаётся малое race-окно PID reuse.
- Повторять pause без понимания предыдущего результата нельзя.
- Таймаут фонового CV — 24 часа wall-clock от запуска,
  ориентировочный предел 12 декабря 2026 около 22:38 МСК.
  Пауза не продлевает этот таймаут.
- Внутри текущего fold нет persisted checkpoint.
  Остановка или потеря CUDA-контекста теряет незавершённый fold.
  Готовые fold-артефакты остаются на диске; штатного restart/resume нет.
- Для освобождения GPU с сохранением прогресса нужен отдельный
  cooperative checkpoint/resume в следующем согласованном протоколе.
