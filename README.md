# observability/logging — структурные логи и их сбор

Часть проекта [Resume Classifier](../../tree/main). Влита в `main` через [PR #31](../../pull/31).
Первая из четырёх веток ДЗ 5.

## Что сделано

- API, воркер и источник пишут в stdout JSON, одна строка — одна запись. Формат задан в одном
  месте, в `logs.py`: structlog для своих записей и `ProcessorFormatter` для логов библиотек
  (uvicorn, FastStream, aio-pika, MLflow), поэтому они выходят тем же JSON.
- Уровень задаёт `LOG_LEVEL`, общие поля у всех записей: `timestamp` (ISO, UTC), `level`, `logger`,
  `event`. Агент сбора добавляет `service`, `container` и `env`.
- `task_id` проходит через RabbitMQ в `correlation_id`. API и источник публикуют задачу с
  `correlation_id = id задачи`, а middleware воркера при получении сообщения кладёт `task_id` и номер
  попытки `attempt` (из заголовка `x-delivery-count`) в contextvars. Поэтому их несёт каждая
  запись обработчика, включая собственные записи FastStream `Received` и `Processed`.
- Проверки здоровья (`/healthz`, `/api/v1/health`) пишутся на уровне DEBUG: при `LOG_LEVEL=INFO` их
  не видно, остальные запросы — на INFO.
- Логи собирает Vector, хранит Loki. Оба стоят в `observability/compose.yaml` с профилями `logs` и
  `observability`: обычный `docker compose up` их не запускает, приложение от них не зависит.

## Ключевые события

| Событие | Сервис | Уровень | Поля |
|---|---|---|---|
| `model_loaded` | API, воркер | INFO | `alias`, `version`, `run_id` |
| `worker_started` | воркер | INFO | `threads`, `prefetch`, `inference_seconds`, `model_aliases` |
| `task_processed` | воркер | INFO | `task_id`, `attempt`, `category`, `model_version` |
| `task_failed` | воркер | ERROR | `task_id`, `attempt`, stacktrace |
| `task_dead_lettered` | воркер | ERROR | `task_id`, `attempt`, `reason`: `delivery_limit` или `invalid_message`, stacktrace |
| `task_rejected_queue_full` | API | WARNING | `task_id`, `retry_after` — ответ 503 |
| `broker_rejected` | источник | WARNING | `task_id`, `attempt`, `retry_in_seconds` — брокер отказал, источник ждёт |
| `source_progress` | источник | INFO | `published`, `rejected`, `rate` — раз в 5 с |
| `worker_stopping` / `worker_stopped` | воркер | INFO | `graceful_timeout_seconds` — начало и конец graceful shutdown |

В логи не попадают пароли и строки подключения (они хранятся как `SecretStr`), а также тексты
резюме: только идентификаторы, категории и версии моделей.

## Сбор и хранение

1. Vector читает логи контейнеров через Docker API: `docker.sock` смонтирован только на чтение, и
   берутся только контейнеры с label `com.docker.compose.project=resume-classifier`, то есть этого
   проекта.
2. JSON-строку Vector разбирает в поля, строку не в JSON (PostgreSQL, RabbitMQ, MLflow) кладёт в
   `event` целиком.
3. В Loki уходят три label: `service`, `level`, `env`. `task_id`, `trace_id` и остальное остаются
   полями записи, их ищут фильтром `{service="worker"} | json | task_id="..."`.

Label в Loki определяет поток: на каждое уникальное сочетание label заводится свой поток со своим
индексом и чанками. С `task_id` в label каждая задача стала бы отдельным потоком из 2–3 строк:
10 000 задач — 10 000 крошечных потоков, индекс растёт быстрее данных, а Loki упирается в лимит
потоков. Сейчас потоков не больше «сервисы × уровни × окружения» — несколько десятков.

Loki работает одним процессом с хранением на диске, логи живут 3 дня (`retention_period: 72h`,
удаляет compactor), контейнер ограничен 256 МБ.

## Почему такой стек

| Вариант | Почему не он |
|---|---|
| Promtail | объявлен устаревшим, Grafana развивает вместо него Alloy |
| Grafana Alloy | универсальный агент для логов, метрик и трейсов; одному docker-хосту его возможности не нужны |
| Elasticsearch / OpenSearch + Logstash | полнотекстовый индекс по всем полям; одной JVM нужно больше всего бюджета стенда в 1,5 ГБ |
| Логи в файлы и `grep` | нет поиска по нескольким сервисам сразу и нет связи с трейсами |

Vector — один бинарник, на стенде занимает около 45 МБ памяти, читает Docker API с фильтром по label и разбирает JSON
своим языком VRL. Loki индексирует только label, а не текст, поэтому укладывается в 256 МБ.

## Как проверить

```bash
docker compose --profile logs up -d
docker compose logs worker | head
```

В Loki (через Grafana из ветки [`observability/grafana`](../../tree/observability/grafana) или запросом к API)
записи воркера видны по `{service="worker"}`, у каждой есть `task_id` и `attempt`.
