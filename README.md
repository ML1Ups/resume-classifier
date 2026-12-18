# Resume Classifier

MLOps-система классификации резюме соискателей по профессиональным направлениям.

## Задача

Автоматически определять профессиональное направление кандидата по его резюме: опыту работы,
образованию, навыкам и другим характеристикам.

## Данные

28 935 резюме и около 48 исходных признаков:

- **табличные и категориальные** — возраст, пол, опыт работы, уровень образования, зарплатные
  ожидания, желаемый график, готовность к переезду и командировкам, знание языков, наличие
  водительских прав и другие;
- **вложенные** — опыт работы (должности, компании, продолжительность, обязанности, достижения)
  и образование (учебные заведения, специальности, квалификации);
- **текстовые** — желаемая должность, описания обязанностей и достижений, профессиональные и
  гибкие навыки.

Датасет содержит персональные данные и в репозитории не хранится. Откуда его взять и как он
готовится к обучению — в [`data/README.md`](data/README.md). В git лежит только учебный набор.

## План

Проект строится как полный ML-пайплайн:

- подготовка и валидация данных;
- обучение и сравнение моделей;
- версионирование данных и моделей;
- автоматизация обучения и тестирования;
- развёртывание модели в виде API;
- мониторинг качества модели и состояния сервиса.

## Ветки

Каждая часть проекта сделана в отдельной ветке и влита в `main` через pull request.
Подробности — в README соответствующей ветки. Префикс ветки — область проекта: `service/`,
`infra/`, `data/`, `model/`, `pipeline/`, `experiment/`, `observability/`; README `main` меняется
только из `docs/`.

| Ветка | Что сделано | PR |
|---|---|---|
| [`service/app`](../../tree/service/app) | асинхронный веб-сервис со служебными эндпоинтами, тесты | [#1](../../pull/1) |
| [`infra/docker-ci`](../../tree/infra/docker-ci) | Docker, docker compose с PostgreSQL, pre-commit, CI | [#2](../../pull/2) |
| [`infra/cd`](../../tree/infra/cd) | CD: публикация версионированного образа в Docker Hub | [#3](../../pull/3) |
| [`infra/multiarch`](../../tree/infra/multiarch) | сборка образа под amd64 и arm64, релиз 0.1.1 | [#4](../../pull/4) |
| [`data/preparation`](../../tree/data/preparation) | подготовка данных, разбиение на train / validation / test, учебный набор | [#17](../../pull/17) |
| [`infra/mlflow-server`](../../tree/infra/mlflow-server) | MLflow Tracking Server с отдельными Backend Store и Artifact Store | [#18](../../pull/18) |
| [`model/training`](../../tree/model/training) | EDA, эксперименты, метрики, реестр моделей и alias `champion` | [#19](../../pull/19) |
| [`model/serving`](../../tree/model/serving) | загрузка модели из реестра, `POST /process`, релиз 0.2.0 | [#20](../../pull/20) |
| [`data/versions`](../../tree/data/versions) | версии датасета v1 и v2, обучение на версии под своим alias | [#23](../../pull/23) |
| [`model/aliases`](../../tree/model/aliases) | модели всех alias при старте, выбор модели в запросе, список версий | [#24](../../pull/24) |
| [`model/evaluation`](../../tree/model/evaluation) | метрики модели на test выбранной версии датасета, релиз 0.3.0 | [#26](../../pull/26) |
| [`pipeline/task-queue`](../../tree/pipeline/task-queue) | RabbitMQ, воркер на FastStream, `POST /api/v1/tasks`, DLQ, 503 при перегрузке | [#27](../../pull/27) |
| [`pipeline/source`](../../tree/pipeline/source) | источник задач, который замедляется по сигналу брокера | [#28](../../pull/28) |
| [`experiment/backpressure`](../../tree/experiment/backpressure) | эксперимент с ограничением нагрузки и без, релиз 0.4.0 | [#29](../../pull/29) |
| [`observability/logging`](../../tree/observability/logging) | JSON-логи с `task_id`, сбор Vector в Loki | [#31](../../pull/31) |
| [`observability/tracing`](../../tree/observability/tracing) | трейсы OpenTelemetry через RabbitMQ, Collector и Tempo | [#32](../../pull/32) |
| [`observability/metrics`](../../tree/observability/metrics) | метрики конвейера в Prometheus | [#33](../../pull/33) |
| [`observability/grafana`](../../tree/observability/grafana) | дашборд «Конвейер», алерты, связь логов и трейсов, релиз 0.5.0 | [#34](../../pull/34) |
| [`observability/agent`](../../tree/observability/agent) | ИИ-агент: вопросы по логам, метрикам и трейсам, возврат задач из DLQ, релиз 0.6.0 | [#36](../../pull/36) |
| [`experiment/graphrag`](../../tree/experiment/graphrag) | GraphRAG на MultiHopRAG: граф знаний, гибридный поиск, сравнение с обычным RAG, релиз 0.7.0 | [#37](../../pull/37) |

## Как ведётся разработка

- `main` — актуальный код; изменения попадают в него через pull request. Исключение — коммит
  `cf81246` с workflow автозакрытия PR: он должен был оказаться в `main` раньше PR, которые
  проверяет, поэтому залит напрямую.
- Push в ветку и pull request запускают CI: линтер, тесты, smoke-тест.
- Merge в `main` и тег версии `vX.Y.Z` запускают CD: образ публикуется в Docker Hub —
  [`asebaie/resume-classifier`](https://hub.docker.com/r/asebaie/resume-classifier).
- Версия проекта хранится в `pyproject.toml`, релиз — git-тег с той же версией.
- README в `main` меняется только из веток `docs/...`: у остальных веток свой README, и CI не
  даст случайно перенести его в `main`.

## Быстрый старт

```bash
cp .env.example .env
TRAIN_DATA_PATH=/input/resumes_demo.csv docker compose up -d --build
```

Команда поднимает API, воркер, RabbitMQ, PostgreSQL и MLflow, обучает модели на учебном наборе
и загружает их в воркер. Для обучения на настоящих данных файл нужно положить в
`data/cv_target.csv` и запустить `docker compose up -d --build` без `TRAIN_DATA_PATH`.

Классификация резюме идёт через очередь:

```bash
curl -X POST http://localhost:8000/api/v1/tasks -H 'Content-Type: application/json' -d '{"text": "Python, FastAPI, PostgreSQL"}'
curl http://localhost:8000/api/v1/tasks/<id>
```

Нагрузочный сценарий — пакетный скоринг файла (нужен `data/evaluation/full.csv`, см.
[`data/README.md`](data/README.md)):

```bash
docker compose --profile load up -d source
```

Документация API — http://localhost:8000/docs, интерфейс MLflow — http://127.0.0.1:5050,
веб-интерфейс RabbitMQ — http://127.0.0.1:15672.

Стек наблюдаемости поднимается профилем, обычный `docker compose up` его не запускает:

```bash
docker compose --profile observability up -d
```

Grafana — http://127.0.0.1:3000, пользователь `admin`, пароль из `GRAFANA_ADMIN_PASSWORD`.

ИИ-агент — ещё один профиль, ему нужен ключ LLM-шлюза в `LLM_API_KEY`:

```bash
docker compose --profile observability --profile agent up -d
```

Swagger агента — http://127.0.0.1:8001/docs.

## Противодавление

Задачи идут по цепочке «источник или API → очередь RabbitMQ на 100 задач → воркеры → PostgreSQL».
Как устроен каждый механизм и почему выбран именно он — в README веток
[`pipeline/task-queue`](../../tree/pipeline/task-queue) и [`pipeline/source`](../../tree/pipeline/source).

- **Брокер → воркер:** `prefetch_count` = 4 = размер пула потоков воркера, inference идёт в пуле и
  не блокирует event loop.
- **Воркер → источник:** очередь ограничена, при заполнении брокер отклоняет публикацию
  (publisher confirms + `x-overflow: reject-publish`), источник ждёт с растущей паузой и повторяет.
- **Граница системы:** клиента API замедлить нельзя, поэтому при полной очереди он сразу получает
  `503` и `Retry-After` — это сброс нагрузки, а не противодавление.
- **Надёжность:** ack после записи результата, 3 повтора с паузой, затем `tasks.dlq`;
  идемпотентность по первичному ключу задачи; graceful shutdown по SIGTERM.

### Эксперимент

Два прогона по 3 минуты: с ограничениями и без, второй воркер подключается на 90-й секунде.
Подробности и методика — в [`experiment/backpressure`](../../tree/experiment/backpressure).

![Эксперимент](docs/experiment/experiment.png)

| Показатель | С ограничениями: 1 → 2 воркера | Без ограничений: 1 → 2 воркера |
|---|---|---|
| Глубина очереди | 77–101 при лимите 100 | до 25 200 |
| Скорость источника | ≈ 8 → ≈ 16 задач/с | ≈ 1650 задач/с |
| Пропускная способность | 8 → 16 задач/с | 8 → 16 задач/с |
| Время выполнения задачи | ≈ 12,5 → ≈ 6,3 с | растёт без предела, 175 с к концу |
| Память RabbitMQ | ≈ 100 МБ | ≈ 165 МБ и растёт с очередью |

**Выводы.** С ограничениями очередь не выходит за лимит, скорость источника сама подстраивается
под пропускную способность воркеров, а второй воркер ускоряет и обработку, и источник без
изменения кода. Без ограничений источник за секунды перекладывает всю работу в брокер: растут
очередь, память брокера и время ожидания каждой задачи.

## Наблюдаемость

Логи, трейсы и метрики собираются в Grafana. Подробности — в README веток
[`observability/logging`](../../tree/observability/logging), [`observability/tracing`](../../tree/observability/tracing),
[`observability/metrics`](../../tree/observability/metrics) и [`observability/grafana`](../../tree/observability/grafana).

```text
app, worker, source ── stdout JSON ──> Vector ──> Loki ───────┐
app, worker, source ── OTLP ──> Collector ──> Tempo ──────────┼──> Grafana
                                Collector <── Prometheus ─────┤
RabbitMQ :15692 <──────────────────────────── Prometheus ─────┘
```

- **Логи:** JSON в stdout, у каждой записи обработки задачи есть `task_id`, номер попытки,
  `trace_id`. В Loki только labels `service`, `level`, `env`.
- **Трейсы:** одна задача — один трейс от `POST /api/v1/tasks` или источника через RabbitMQ до
  inference и записи в БД. Контекст идёт в заголовке `traceparent`.
- **Метрики:** скорость источника и воркеров, время inference и ответа API, глубина очереди, 503,
  DLQ, память процессов.
- **Grafana:** дашборд «Конвейер» и алерты (очередь заполнена больше чем на 90 % дольше минуты,
  сообщения в DLQ). Из лога один клик до трейса, из трейса — до его логов.
- Стек занимает под нагрузкой около 700 МиБ при лимитах 1,3 ГиБ. Приложение работает и без него:
  `OTEL_SDK_DISABLED=true` выключает телеметрию, а недоступный Collector не замедляет обработку.

## ИИ-агент

Агент отвечает на вопросы о работе конвейера и выполняет действия. Подробности — в README ветки
[`observability/agent`](../../tree/observability/agent).

- Вопрос задаётся в `POST /api/v1/agent`. Модель `bonsai2-27b` через учебный OpenAI-совместимый
  шлюз сама выбирает инструменты: поиск в логах Loki, PromQL-запросы к Prometheus, трейсы из Tempo,
  задачи из API.
- Действия: классифицировать резюме и вернуть задачи из DLQ в очередь. Возврат из DLQ агент только
  предлагает, выполняется он после подтверждения человеком — `POST /api/v1/agent/actions/{id}`.
- В ответе — список вызванных инструментов с результатами, видно, на чём основан ответ.
- Один агент вместо нескольких и текст вместо картинок — обоснование с цифрами в README ветки.

## GraphRAG

Лабораторная работа 7 — отдельная папка [`graphrag`](graphrag) со своей группой зависимостей, сервис
она не затрагивает. Граф знаний по 609 статьям [MultiHopRAG](https://huggingface.co/datasets/yixuantt/MultiHopRAG)
ищет статьи-доказательства для многошаговых вопросов. Полный отчёт — в
[`graphrag/README.md`](graphrag/README.md).

- Узлы графа — статьи, издания, даты и сущности. Граф NER строится за 0 токенов, граф LLM — за
  1,75 млн токенов учебного шлюза.
- Поиск — Personalized PageRank от сущностей, изданий и дат вопроса вместе с BM25 и векторами.
  Найденные статьи сжимаются до самых важных предложений.
- На 400 контрольных вопросах Recall@4 — 0,754 при 372 токенах на запрос. У обычного векторного
  RAG — 0,577 при ~1100 токенах, у BM25 — 0,674.
- Как скачать данные, построить индексы, запустить оценку и демо — в отчёте.
