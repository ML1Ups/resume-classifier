# observability/tracing — распределённые трейсы

Часть проекта [Resume Classifier](../../tree/main). Влита в `main` через [PR #32](../../pull/32).
Вторая из четырёх веток ДЗ 5.

## Что сделано

- В API, воркере и источнике подключён OpenTelemetry SDK (`telemetry.py`): трейсы уходят по OTLP
  HTTP в OpenTelemetry Collector, оттуда в Tempo.
- Вся настройка — переменные `OTEL_*` в `docker-compose.yml`: адрес Collector, таймаут экспорта,
  сэмплер, имя сервиса, атрибуты ресурса, `OTEL_SDK_DISABLED`.
- Контекст трейса идёт через RabbitMQ в заголовке W3C `traceparent`: middleware FastStream
  `RabbitTelemetryMiddleware` добавляет его при публикации и читает при получении.
- В каждой записи лога внутри спана есть `trace_id` и `span_id`, в том числе в логах библиотек.
- Collector и Tempo стоят в `observability/compose.yaml` с профилями `traces` и `observability`.

## Один трейс на задачу

```text
app     POST /api/v1/tasks
app       INSERT INTO tasks …                  (asyncpg)
app       default.tasks publish
worker      default.tasks process              task.attempt, task.queue_seconds
worker        inference                        model.alias, model.version
worker        save_result → INSERT …           task.category
```

- Время ожидания в очереди видно как разрыв между `publish` и `process`, а также в атрибуте
  `task.queue_seconds`.
- Inference идёт в пуле потоков, а контекст OpenTelemetry хранится в contextvars, которые поток
  пула не наследует. Поэтому функция запускается через `contextvars.copy_context().run`, и спан
  `inference` остаётся дочерним для `process`.
- У источника корень трейса — спан `submit_task`. Каждый отказ брокера — событие `broker_rejected`
  с номером попытки и паузой, итог — атрибут `task.rejections`.

## Ошибки

- Исключение при обработке: спан `process` получает статус ERROR, исключение со stacktrace
  записывается событием (`record_exception`), номер попытки — в `task.attempt`.
- При повторной доставке сообщение сохраняет заголовки, включая `traceparent`. Поэтому все попытки —
  отдельные спаны `process` в одном трейсе. На последней попытке, перед уходом в `tasks.dlq`,
  добавляется событие `dead_lettered`.
- Ответ 503: у спана `POST /api/v1/tasks` код 503, а запись `task_rejected_queue_full` в логе
  несёт тот же `trace_id`.

## Сервисы и экземпляры

| Атрибут | Откуда | Значение |
|---|---|---|
| `service.name` | `OTEL_SERVICE_NAME` | `app`, `worker`, `source` |
| `service.version` | код | версия пакета |
| `deployment.environment.name` | `OTEL_RESOURCE_ATTRIBUTES` | `DEPLOYMENT_ENV`, по умолчанию `dev` |
| `host.name` | детектор `host` | hostname контейнера |
| `service.instance.id` | Collector копирует из `host.name` | у двух воркеров разные |

## Collector

Приложение знает только адрес Collector, хранилище можно заменить без изменения кода. Конвейер
трейсов — `memory_limiter → resource → batch → Tempo`:

- `memory_limiter` при превышении 150 МБ перестаёт принимать данные, и Collector не падает по OOM;
- `resource` проставляет `service.instance.id`;
- `batch` собирает спаны пачками по 1024 или раз в 2 с: меньше запросов к Tempo. В Collector 0.167
  он помечен устаревшим, оставлен по условию задания.

Tempo хранит трейсы на диске 24 часа, контейнер ограничен 256 МБ.

## Сэмплирование

На стенде — `OTEL_TRACES_SAMPLER=parentbased_always_on`: сохраняется каждый трейс. Нагрузка — до
20 задач/с, а на защите нужно найти трейс любой задачи по её id.

В проде при сотнях запросов в секунду хранить всё дорого, поэтому:

- `OTEL_TRACES_SAMPLER=parentbased_traceidratio`, `OTEL_TRACES_SAMPLER_ARG=0.05` — 5 % трейсов.
  `parentbased` значит, что решение принимает только первый сервис, остальные следуют флагу из
  `traceparent`, и трейс не рвётся;
- такой head sampling теряет 95 % ошибок, поэтому в Collector добавляют `tail_sampling`: все трейсы
  с ошибкой или дольше порога плюс доля остальных. Для этого спаны одного трейса должны приходить в
  один Collector, а он держит их в памяти до решения.

Переключение — только переменными окружения, без изменения кода.

## Без стека наблюдаемости

- `OTEL_SDK_DISABLED=true` выключает SDK целиком.
- Если Collector недоступен, экспорт идёт в фоновом потоке и не тормозит обработку: при
  остановленном Collector воркер продолжал обрабатывать задачи с той же скоростью. Таймаут экспорта
  `OTEL_EXPORTER_OTLP_TIMEOUT=2` с: при выходе SDK пытается дослать данные, и остановка воркера без
  Collector занимает 4 с вместо 23 с при таймауте по умолчанию 10 с.

## Почему Tempo

| Вариант | Почему не он |
|---|---|
| Jaeger all-in-one | хранит трейсы в памяти и теряет их при перезапуске; отдельное хранилище — ещё один сервис |
| Отправлять из SDK прямо в Tempo | без `memory_limiter` и `batch`, адрес хранилища зашит в каждый сервис |

Tempo индексирует только `trace_id` и хранит блоки на диске. Из Grafana трейс открывается по
`trace_id` из лога, а из трейса — его логи.

## Как проверить

```bash
docker compose --profile traces up -d
curl -X POST http://localhost:8000/api/v1/tasks -H 'Content-Type: application/json' -d '{"text": "Python, FastAPI"}'
```

В Grafana (ветка [`observability/grafana`](../../tree/observability/grafana)): Explore → Tempo → поиск по
`service.name = app`.
