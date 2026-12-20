# Проект по MLOps

Задача — предсказание цены ночи по характеристикам жилья

CatBoost обучается на логарифме цены. При прогнозе Pipeline применяет экспоненту, чтобы вернуть цену в фунтах.

## Запуск

В терминале из папки проекта:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --sys-prefix --name london-mlops --display-name "Python (london-mlops)"
```

Если используете uv, вместо первой команды выполните `uv venv --seed --python 3.11 .venv`.

Настройки учебного S3:

```bash
export S3_ENDPOINT_URL=https://storage.yandexcloud.net
export AWS_DEFAULT_REGION=ru-central1
export S3_BUCKET=mlops26-course-bucket
export S3_TRAIN_KEY=prepared/train.csv
```

Введите по очереди значения из `secretkeys.py`. При вводе ключи не отображаются.

```zsh
read -rs 'AWS_ACCESS_KEY_ID?Значение KEY_ID: ' && export AWS_ACCESS_KEY_ID && echo
read -rs 'AWS_SECRET_ACCESS_KEY?Значение ACCESS_KEY: ' && export AWS_SECRET_ACCESS_KEY && echo
```

Запустите Jupyter в том же терминале:

```bash
python -m jupyterlab 01_read_data.ipynb
```

Выберите ядро **Python (london-mlops)** и нажмите **Run → Run All Cells**. Ноутбук сохранит копию в `data/train.csv` и проверит, что её можно прочитать, если файл в S3 недоступен.

## Обучение

Запустите `python -m jupyterlab 01_training.ipynb`.

## Обучение в Docker

Запустите Docker Desktop и выполните `docker compose up --build train` из терминала с ключами S3. После обучения в томе `models` появится файл `model.pkl`.

## API

Запустите `docker compose up --build` в терминале с ключами S3. Когда обучение закончится и запустится API, откройте второй терминал и отправьте запрос:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"latitude":51.51,"longitude":-0.12,"accommodates":2,"bathrooms":1,"bedrooms":1,"beds":1,"minimum_nights":2,"neighbourhood_cleansed":"Westminster","property_type":"Entire rental unit","room_type":"Entire home/apt"}'
```

Ответ `{"price_gbp":235.99}` — прогноз цены за ночь в фунтах. Чтобы остановить сервисы, выполните `docker compose down` из папки проекта.

## MLflow

В терминале с ключами S3 выполните:

```bash
python -m pip install -r requirements-mlflow.txt
python -m jupyterlab 03_mlflow.ipynb
```

Запустите все ячейки. На выходе мы получим таблицу с ошибками двух моделей в фунтах за ночь.  
Параметры, метрики и обученные модели сохраняются в `mlruns/`

## Тесты

Выполните из папки проекта:

```bash
python -m pip install -r requirements-test.txt
pytest
```

## ci

При push и pull request GitHub запускает pytest. Результат виден во вкладке Actions.

## streamlit

```bash
python -m pip install -r requirements-streamlit.txt
streamlit run app.py
```

В папке `examples/` лежат прогнозы модели глубины 6 по июньской и сентябрьской выборкам. В приложении можно заменить любой CSV своим файлом со столбцом `price_gbp`. Во вкладке «Карта и подбор» выберите район, тип жилья, число гостей, длительность и бюджет за ночь. Карта использует картографическую подложку CARTO через интернет. Для подбора нужны дополнительные поля из примеров CSV. Из подбора исключаются строки с пропущенными условиями, некорректными координатами и неположительной ценой. CSV только с ценами подходит для вкладки «Сравнение выборок». На гистограмме показаны доли объявлений в одинаковых ценовых интервалах.

## statistics

Для дополнительного задания запустите `python -m jupyterlab 04_statistics.ipynb` в окружении проекта с ключами S3. Ноутбук сравнивает ошибки двух моделей на одних и тех же объявлениях за сентябрь.
