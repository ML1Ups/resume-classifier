# observability/metrics — метрики конвейера

Часть проекта [Resume Classifier](../../tree/main). Влита в `main` через [PR #33](../../pull/33).
Третья из четырёх веток ДЗ 5.

## Что сделано

- API, воркер и источник отдают метрики через OpenTelemetry SDK по OTLP в тот же Collector, что и
  трейсы. Collector выставляет их для Prometheus на `:8889`.
- Prometheus дополнительно сам забирает метрики очередей из плагина RabbitMQ на `:15692`.
- Prometheus стоит в `observability/compose.yaml` с профилями `metrics` и `observability`, хранит
  метрики 2 дня.

## Метрики

| Метрика в Prometheus | Тип | Labels | Откуда |
|---|---|---|---|
| `http_server_request_duration_seconds` | гистограмма | `http_route`, `http_request_method`, `http_response_status_code` | API, инструментация FastAPI |
| `source_tasks_published_total` | счётчик | — | источник |
| `source_broker_rejections_total` | счётчик | — | источник: отказы брокера |
| `source_wait_duration_seconds_total` | счётчик | — | источник: суммарное время ожидания |
| `worker_tasks_processed_total` | счётчик | `result`: `ok`, `error`, `dlq` | воркер |
| `worker_inference_duration_seconds` | гистограмма | — | воркер |
| `worker_tasks_in_progress` | gauge | — | воркер |
| `worker_redeliveries_total` | счётчик | — | воркер: повторные доставки |
| `tasks_queue_limit` | gauge | — | воркер: `x-max-length` очереди |
| `process_memory_usage_bytes` | gauge | — | все три сервиса, инструментация system-metrics |
| `rabbitmq_detailed_queue_messages_ready`, `…_unacked`, `…_messages` | gauge | `queue` | плагин Prometheus в RabbitMQ |
| `messaging_publish_duration_seconds`, `messaging_process_duration_seconds` | гистограмма | очередь, операция | FastStream, middleware OpenTelemetry |

У каждой метрики приложения есть `job` (имя сервиса) и `instance` (hostname контейнера), так два
воркера различаются.

Бакеты гистограммы inference считаются от настроенного времени: `INFERENCE_SECONDS` × (0,5; 0,8;
0,9; 1; 1,1; 1,25; 1,5; 2; 3; 5; 10). При 0,5 с это 0,25 … 5 с: границы плотные около ожидаемого
значения, где лежит основная масса, и редкие в хвосте. Стандартные границы OpenTelemetry (0, 5, 10,
25 … 10 000) рассчитаны на миллисекунды: в гистограмме в секундах всё время inference попало бы в
один бакет 0–5 с, и перцентили были бы бессмысленны. Для HTTP бакеты от 1 мс до 2,5 с: ответ API —
это запись в БД и публикация, без inference.

## Push и pull

| Откуда | Как | Почему |
|---|---|---|
| API, воркер, источник → Collector | push, OTLP раз в 5 с | источник — короткая пакетная задача: при pull он может завершиться между двумя опросами, и его последние счётчики пропадут, понадобился бы Pushgateway. Ещё при pull Prometheus пришлось бы находить каждую реплику воркера после `--scale`, а при push реплики приходят сами. Метрики и трейсы идут по одному каналу |
| Collector → Prometheus | pull раз в 5 с | Collector живёт постоянно, Prometheus видит, жив ли он (`up`) |
| RabbitMQ → Prometheus | pull раз в 5 с | плагин уже отдаёт метрики по HTTP; берутся только метрики очередей vhost `/` |

## Labels и число рядов

Labels только с ограниченным набором значений: сервис, экземпляр, маршрут HTTP (шаблон
`/api/v1/tasks/{task_id}`, а не путь с id), метод, код ответа, результат обработки, имя очереди.
`task_id`, текст или модель в labels нет.

Оценка числа рядов. На стенде с двумя воркерами под нагрузкой Prometheus хранит 336 рядов:

| Сервис | Рядов | Из чего складывается |
|---|---|---|
| `app` | 172 | 3 гистограммы HTTP (длительность, размер запроса и ответа) × сочетания маршрута, метода и кода, публикация в RabbitMQ |
| `worker` | 95 | на воркер ~48: гистограмма inference (11 границ + `+Inf`, `sum`, `count` = 14 рядов), обработка сообщений, счётчики |
| `source` | 41 | публикация в RabbitMQ, три счётчика, память |
| `rabbitmq` | 23 | метрики очередей `tasks` и `tasks.dlq` |
| `otel-collector` | 5 | служебные `up`, `scrape_*` |

Рост: каждый новый воркер добавляет ~48 рядов, каждое новое сочетание «маршрут, метод, код» в
API — ~40. Даже при 10 воркерах и всех маршрутах API рядов меньше 2 000.

Если добавить в labels `task_id`, каждая задача породит свои ряды: у воркера ~16 (гистограмма
inference и счётчики). При 8 задачах/с это ~130 новых рядов в секунду и ~460 000 за час, и
Prometheus держит их все 2 дня. Память растёт без предела, запросы по метрике перебирают сотни
тысяч рядов. Идентификатору задачи место в логах и трейсах, а не в метриках.

## Как проверить

```bash
docker compose --profile metrics up -d
```

Prometheus — http://127.0.0.1:9090, например `rate(worker_tasks_processed_total[1m])` или
`rabbitmq_detailed_queue_messages_ready{queue="tasks"}`.
