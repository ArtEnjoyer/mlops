# ДЗ-2. Запуск и проверка

Команды выполняются из чистого клона сдаваемого коммита в Bash с доступом к Docker. На Windows подойдёт WSL с интеграцией Docker Desktop. Для WSL клонируйте репозиторий с LF (`git -c core.autocrlf=false clone`).

## Подготовка

```bash
cd homework/02-model-service/starter
bash run_tools.sh python download_model.py
bash run_tools.sh pytest -q tests/test_given.py
bash run_tools.sh python -m grpc_tools.protoc -Iproto --python_out=. --grpc_python_out=. proto/predict.proto
bash run_tools.sh pytest -q
```

## Запуск обоих сервисов

```bash
docker build -t hw2:model .
docker volume create hw2-logs
assets=$(cd ../assets && pwd)

start_http() {
  docker run -d --name hw2-http --network hw2-network -p 127.0.0.1:8000:8000 \
    --mount "type=bind,source=$assets,target=/models,readonly" \
    --mount type=volume,source=hw2-logs,target=/logs hw2:model http
}

start_http
docker run -d --name hw2-grpc --network hw2-network -p 127.0.0.1:50051:50051 \
  --mount "type=bind,source=$assets,target=/models,readonly" \
  --mount type=volume,source=hw2-logs,target=/logs hw2:model grpc
curl -fsS --retry 30 --retry-delay 2 --retry-connrefused http://127.0.0.1:8000/health
docker logs hw2-grpc
```

После появления `gRPC ready` проверьте ответы трёх интерфейсов.

```bash
bash run_tools.sh python check.py --http http://hw2-http:8000 --grpc hw2-grpc:50051 --report state/responses.json
```

## Хранение данных

Проверка записи в каталог модели должна завершиться ошибкой `Read-only file system`.

```bash
docker exec hw2-http python -c 'from pathlib import Path; Path("/models/write-probe").write_text("x")'
```

Найдите запись gRPC в журнале HTTP-контейнера и проверьте, что та же запись доступна после замены контейнеров.

```bash
grpc_id=$(bash run_tools.sh python -c 'import json; from pathlib import Path; print(next(row["request_id"] for row in json.loads(Path("state/responses.json").read_text()) if row["protocol"] == "grpc"))')
before=$(docker exec hw2-http cat /logs/requests.jsonl | grep -F "\"request_id\": \"$grpc_id\"")
docker rm -f hw2-http hw2-grpc
start_http
after=$(docker exec hw2-http cat /logs/requests.jsonl | grep -F "\"request_id\": \"$grpc_id\"")
test -n "$before" && test "$before" = "$after" && printf '%s\n' "$before" "$after"
docker rm -f hw2-http
```

При запуске с пустым каталогом сервис должен завершиться ошибкой `Model files missing`.

```bash
empty_dir=$(mktemp -d "$PWD/state/empty-model.XXXXXX")
docker run --rm --mount "type=bind,source=$empty_dir,target=/models,readonly" hw2:model http
rmdir "$empty_dir"
```

## Дополнительные тесты

- `test_accepts_png_at_pixel_limit` ловит ошибку, при которой PNG ровно на 1 048 576 пикселей отклоняется.
- `test_rejects_png_with_bad_checksum` проверяет, что ошибка Pillow при проверке контрольной суммы PNG превращается в ошибку валидации входа.

## Результаты

Проверки запускались в Docker Desktop 4.38.0 (`linux/amd64`) из PowerShell.

```text
Model download OK; all SHA-256 match
9 passed in 29.33s
28 passed, 1 warning in 26.58s
```

Предупреждение относится к использованию `httpx` в тестовом клиенте Starlette.

```text
{"ready":true,"model_version":"smolvlm-256m-7e3e67edbbed-caption-v1"}
gRPC ready model_version=smolvlm-256m-7e3e67edbbed-caption-v1
cats-default: In this image we can see two cats on the couch.
bee-24: In this image there are flowers and plants.
candy-24: In this image we can see a hand with some objects on it.
cats-one-token: In
OK: 4 captions × Python/HTTP/gRPC; 6 shared invalid inputs + invalid HTTP base64
```

```text
OSError: [Errno 30] Read-only file system: '/models/write-probe'
FileNotFoundError: Model files missing in /models
```

Одна и та же запись gRPC из HTTP-контейнера до и после замены контейнеров.

```text
Before replacement: {"time": 1795398291.4076703, "protocol": "grpc", "max_new_tokens": 24, "caption": "In this image we can see two cats on the couch.", "model_version": "smolvlm-256m-7e3e67edbbed-caption-v1", "request_id": "9196d7ecd38046b5a298873614449673", "image_sha256": "03e3947df1ec190bbcc1f3cf47e56a5b60f9415be1ba072d1837d49380538b5c"}
After replacement: {"time": 1795398291.4076703, "protocol": "grpc", "max_new_tokens": 24, "caption": "In this image we can see two cats on the couch.", "model_version": "smolvlm-256m-7e3e67edbbed-caption-v1", "request_id": "9196d7ecd38046b5a298873614449673", "image_sha256": "03e3947df1ec190bbcc1f3cf47e56a5b60f9415be1ba072d1837d49380538b5c"}
```
