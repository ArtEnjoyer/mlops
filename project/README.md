# Поиск новостей по заголовку

По английскому заголовку сервис находит пять близких описаний из архива AG News. Это помогает редактору найти статью, когда он помнит заголовок или событие. Один ID соответствует одной статье. [Задание](ASSIGNMENT.md)

## Запуск

Команды выполняются из папки с `compose.yaml`. Нужны Python 3.11 и Docker с Linux-контейнерами x86-64 и Compose v2 с поддержкой `--wait`. Поиск работает на CPU.

Для Windows подойдёт PowerShell.

```powershell
py -3.11 -m venv .venv
Set-Alias python (Resolve-Path .venv/Scripts/python.exe).Path
```

В Bash активируйте окружение так.

```bash
python3.11 -m venv .venv
. .venv/bin/activate
```

Дальше команды одинаковые в обеих оболочках.

```sh
python -m pip install -r requirements.txt
python prepare_data.py
python build_index.py --count 100000 --output artifacts
docker compose up --build -d --wait
python client.py "Sony will delay EU debut of PlayStation 3"
python -m unittest discover -s tests -v
python evaluate.py --report artifacts/evaluation.json
docker compose down
```

Датасет и веса скачиваются при первом запуске. Для повторного запуска с готовым индексом достаточно `docker compose up -d --wait`. Команда `python client.py --id 417` позволяет подать на вход описание статьи из каталога.

## Данные и поиск

Из AG News берётся Parquet `pair/train` в исходном порядке. Для сравнения описаний код декодирует HTML-сущности, применяет Unicode NFKC, сворачивает пробелы и приводит текст к одному регистру. Пропускаются повторы, строки с пустым заголовком, описания короче четырёх слов и описания, совпадающие с заголовком. Первые 100 000 подходящих статей получают ID от 0 до 99 999. Исходные заголовки и описания доступны по ID в таблице `articles` файла `artifacts/catalog.sqlite`. [Версия датасета AG News](https://huggingface.co/datasets/sentence-transformers/agnews/tree/e8a1e3d19a3c0c6da937ceaebc94a120b5003b9d)

В индекс попадают только описания. Сборщик и клиент используют одну модель `minishlab/potion-base-8M`. После обработки HTML, Unicode и пробелов токенизатор модели оставляет до 512 токенов. Код усредняет векторы известных токенов и делит результат на его L2-норму. Для таких векторов скалярное произведение равно косинусной близости, поэтому для точного поиска подходит FAISS `IndexFlatIP`. Полная сборка содержит 100 000 векторов размерности 256 и 100 000 уникальных ID. [Версия модели на Hugging Face](https://huggingface.co/minishlab/potion-base-8M/tree/bf8b056651a2c21b8d2565580b8569da283cab23)

Triton загружает `artifacts/index.faiss` при старте единственной модели `search` на Python backend. Клиент отправляет `EMBEDDING FP32[256]` по HTTP на `127.0.0.1:8500/v2/models/search/infer`, получает `NEIGHBOR_IDS INT64[5]` в порядке убывания близости и находит тексты в SQLite.

## Прототип и ресурсы

Прототип собирается командой `python build_index.py --count 1000 --output artifacts-prototype`. Перед запуском Compose в PowerShell задайте `$env:ARTIFACTS_DIR = './artifacts-prototype'`, в Bash — `export ARTIFACTS_DIR=./artifacts-prototype`.

```sh
docker compose up --build -d --wait
python client.py --id 417 --artifacts artifacts-prototype
docker compose down
```

В прототипе запрос по статье 417 вернул `[417, 429, 751, 616, 8]`. Первый ID открыл «Kerry Pulls Ad of McCain Smear Complaint». Чтобы вернуться к полному индексу, выполните `Remove-Item Env:ARTIFACTS_DIR` в PowerShell или `unset ARTIFACTS_DIR` в Bash.

Замеры получены на Ryzen 7 7735HS под Windows с Python 3.11.9, при размере партии 512 и уже скачанных исходниках. Размеры ниже даны в десятичных МБ.

- На 1000 статьях сборка заняла 0,38 с, индекс — 1,02 МБ, пиковая память процесса — 121 МБ.
- На 100 000 статьях сборка заняла 8,31 с, индекс — 102,4 МБ, SQLite — 25,4 МБ, пиковая память — 352 МБ. Кэш датасета и модели занял ещё 235 МБ.
- Образ `agnews-triton:0.7.0` занял 694 МБ, запущенный сервер с полным каталогом использовал около 149 МБ памяти. Проверенная конфигурация — Triton 2.51.0 из `nvidia-pytriton==0.7.0`, FAISS 1.12.0, Docker Engine 27.5.1 и Compose 2.32.4. [Dockerfile](Dockerfile) · [Зависимости клиента](requirements.txt)

## Результаты

В сохранённом прогоне тест пересчитал эмбеддинги всех 100 000 описаний и сверил их с индексом. Для сетевой проверки взяты 12 фиксированных ID из разных частей каталога, включая первую и последнюю записи. У каждого из этих примеров первое место однозначно. При запросе по исходному описанию **12 из 12 статей** вернулись первыми, и все пять ID каждого ответа удалось открыть. Triton отклонил вектор длины 255 с HTTP 400, а на следующий запрос правильной длины вернул `[0, 26697, 76817, 37492, 76809]`.

Для проверки по заголовкам заранее выбраны 12 статей из начала корпуса. У каждого заголовка указан ID его описания и деталь события, по которой можно проверить пару. Скрипт проверяет, что ни один из этих заголовков целиком не встречается среди индексируемых описаний. **Hit@5 составил 8/12 (66,7%)**. Семь исходных статей оказались первыми, одна — второй. Дополнительный запрос про стероиды в бейсболе разобран в отчёте отдельно. [Разметка с пояснениями](queries.json) · [Ответы сервера](results/full.json)

В предыдущих проверках с пустым кэшем на Windows и Debian все четыре теста прошли. Совпали содержимое индекса FAISS, все записи каталога и пятёрки ID для проверочных запросов.

### Пример ответа

Для заголовка `Sony will delay EU debut of PlayStation 3` сервер вернул `[64228, 16734, 8135, 22791, 73571]`. Ниже приведены описания в порядке ответа клиента.

1. **64228** — Sony's long-awaited PlayStation 3 console will not be available in Europe until March, the company admits.
2. **16734** — US gamers will be able to buy Sony's PlayStation Portable from 24 March, but there is no news of a Europe debut.
3. **8135** — Sony's upgrade video-game console PlayStation 3 will be delayed until March in Europe, but will go on sale in November as planned in the U.S. and Japan, the executive in charge of the project said Wednesday.
4. **22791** — Gamers in Europe will have to wait a bit longer than expected to get their hands on the PlayStation 3, with Sony announcing that production glitches have pushed back the launch of its next-generation console until March 2007.
5. **73571** — Sony said it would delay the European introduction of its PlayStation 3 machine because of inadequate supplies of a component.

Четыре описания сообщают о переносе европейского запуска PlayStation 3. Статья на втором месте рассказывает о выходе портативной PSP в США. Ожидалась статья под ID 6. Она не попала в пятёрку, поэтому этот заголовок дал ноль при подсчёте Hit@5.
