# HW5. Поток транзакций и мониторинг данных

Проект по контракту `hw5-stream-v1` ([TECHNICAL.md](TECHNICAL.md)): офлайн-контур
HW4 (Airflow + Spark → Parquet в seaweedfs → Redis), модели HW4 в MLflow,
потоковый обработчик Redis Streams и мониторинг данных.

## Запуск

```bash
cd hw5
docker compose up --build --wait
```

Первая сборка скачивает образы и зависимости (Airflow, Spark, MLflow) — это
долго; дальше работает кеш. После старта активную версию выбирает проверка
(или вы вручную):

```bash
curl -s -X POST http://127.0.0.1:8080/admin/activate -H 'Content-Type: application/json' \
  -d '{"model_name":"hw4-logistic","model_version":"1","activation_id":"local-1"}'
```

Чистая среда: `docker compose down -v --remove-orphans`. Локальная проверка
(из корня репозитория): `sh check.sh HW5`.

Подача событий/заданий и наблюдение — в [data/SCENARIOS.md](data/SCENARIOS.md),
действия по алертам — в [runbook.md](runbook.md).

## Сервисы

| Сервис | Порт | Что делает |
|---|---|---|
| `postgres` | внутри | базы `hw` (HW4 `hw4.*`, поток `hw5.*`), `airflow`, `mlflow` |
| `redis` | внутри | признаки HW4 (`hw4:features:*`) и Redis Streams `hw5:events`, `hw5:requests`; AOF `appendfsync always` |
| `seaweedfs` | внутри | S3: вход, Parquet признаков, артефакты MLflow (бакет `hw4`) |
| `spark-master`, `spark-worker` | внутри | Spark 3.5.4 standalone |
| `airflow-init`, `airflow-webserver`, `airflow-scheduler` | внутри | Airflow 2.10.5, DAG `hw4_feature_build` |
| `feature-build` | — | одноразовый: кладёт вход в seaweedfs, запускает DAG и ждёт успеха |
| `feature-loader` | — | одноразовый: Parquet → Redis `hw4:features:<client_id>:<as_of>` |
| `mlflow` | внутри | MLflow 2.22.0; при старте регистрирует `models/<name>/<version>` без обучения (идемпотентно) |
| `model-service` | 8082 | инференс по паре модель+версия, артефакты из MLflow, проверка SHA-256 |
| `feature-service` | 8081 | офлайн-признаки HW4 из Redis |
| `stream-worker` | 8083 | поток событий и заданий, учебное время, точки паузы |
| `monitor` | 8084 | отчёт мониторинга и алерты |
| `gateway` | **8080** (единственный опубликованный) | HW4 API + `GET /predictions/{request_id}` |

## Как устроен поток

- `stream-worker` при старте создаёт потоки и группу `hw5-workers`
  (`XGROUP CREATE ... 0 MKSTREAM`, BUSYGROUP игнорируется), забирает
  неподтверждённые записи прежнего потребителя (`XAUTOCLAIM`) и дочитывает свой
  PEL, затем читает новые записи по возрастанию ID.
- Каждая запись `hw5:events` обрабатывается **одной транзакцией Postgres**:
  проверка схемы → идентичность `event_id` (duplicate/conflict) → закрытие
  (`closed_past`) → применение; там же счётчики и журнал терминального исхода
  `hw5.journal` (ключ — ID записи потока). `XACK` — только после commit, поэтому
  повторная доставка той же записи опознаётся по журналу и не меняет счётчики.
- Задание `hw5:requests`: фиксация выбора (8 признаков) в `hw5.requests` до
  вызова модели; для `ok` пара модели фиксируется один раз при первом чтении
  непустой `hw4.active_model`. Результат пишется в `hw5.predictions` до `XACK`
  (неизменяемый, `ON CONFLICT DO NOTHING`). Если активной версии нет или
  `model-service` недоступен — задание ждёт в памяти и повторяется, не
  блокируя события и `no_history`.
- `last_event_id`/`last_request_id` — непрерывная граница: наибольший ID в
  журнале, меньший самой ранней нетерминальной записи из `XPENDING`.
- Учебное время (`hw5.clock`) и счётчики окна `since_last_advance` хранятся в
  Postgres; начальные `now = closed_until = observed_from` пишутся только в
  чистую БД.

Признаки считаются точной Decimal-арифметикой (half-even) из принятых
событий клиента со днём `< as_of`; окна `[as_of−90, as_of)` и `[as_of−30, as_of)`.

## Переменные окружения

| Переменная | Где | По умолчанию | Назначение |
|---|---|---|---|
| `HW5_INPUT_DIR` | хост (compose) | `./input` (запасной вариант — `HW4_INPUT_DIR`) | каталог входа, монтируется read-only в `/input` |
| `HW5_PG_DSN` | python-сервисы | `postgresql://hw:hw@postgres:5432/hw` | Postgres состояния |
| `REDIS_HOST`, `REDIS_PORT` | python-сервисы | `redis`, `6379` | Redis |
| `MLFLOW_TRACKING_URI` | model-service, gateway | `http://mlflow:5000` | MLflow |
| `MODEL_SERVICE_URL` | gateway, stream-worker | `http://model-service:8082` | инференс |
| `FEATURE_SERVICE_URL` | gateway | `http://feature-service:8081` | признаки HW4 |
| `HW5_INPUT_PATH` | stream-worker, monitor, feature-build | `/input` | откуда читать `request.json` |
| `HW5_CONSUMER` | stream-worker | `stream-worker` | имя потребителя в группе |
| `HW5_MODEL_CONNECT_TIMEOUT` | stream-worker | `2` | таймаут соединения с model-service, с |
| `HW5_MODEL_TIMEOUT` | stream-worker | `60` | таймаут ответа model-service, с |
| `HW5_RETRY_SECONDS` | stream-worker | `1` | пауза между попытками для ожидающих заданий, с |
| `S3_ENDPOINT`, `S3_ACCESS_KEY`, `S3_SECRET_KEY` | offline, mlflow | seaweedfs, `hw5-local` | S3 seaweedfs (локальные учётные данные) |
| `MLFLOW_ARTIFACTS_DESTINATION` | mlflow | `s3://hw4/mlflow` | хранилище артефактов MLflow |
| `LOG_LEVEL` | python-сервисы | `INFO` | уровень логов |

## Зависимости

- `requirements.lock` — закреплённые с хешами зависимости образа python-сервисов
  (`service/Dockerfile`, установка `pip --require-hashes`);
- `service/mlflow/requirements.lock` — образ MLflow;
- `offline/feature-build/constraints-3.12.txt` — constraints Airflow 2.10.5;
- версии образов и библиотек — `versions.json`; все `FROM` закреплены по sha256.

## Структура

```text
hw5/
  compose.yaml, requirements.lock, README.md, runbook.md
  service/
    Dockerfile            общий образ python-сервисов
    common/hw5lib/        общий код: схема БД, правила признаков, мониторинг
    gateway/ feature-service/ model-service/ stream-worker/ monitor/
    mlflow/               сервер MLflow + регистрация моделей
    postgres/init.sql     базы airflow и mlflow
    seaweedfs/s3.json     локальные учётные данные S3
  offline/
    feature-build/        образ Airflow, DAG, Spark-задача, запуск DAG
    feature-loader/       Parquet → Redis
    spark/                образ Spark
  models/ config/ data/ input/ versions.json   ← из стартового репозитория
```
