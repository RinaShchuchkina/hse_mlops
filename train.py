import os
import pickle
from pathlib import Path
from tempfile import NamedTemporaryFile

import boto3
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import Pipeline


NUMERIC = ['latitude', 'longitude', 'accommodates', 'bathrooms', 'bedrooms', 'beds', 'minimum_nights']
CATEGORICAL = ['neighbourhood_cleansed', 'property_type', 'room_type']
FEATURES = NUMERIC + CATEGORICAL


def read_listings():
    s3 = boto3.client(
        's3',
        endpoint_url=os.getenv('S3_ENDPOINT_URL', 'https://storage.yandexcloud.net'),
        region_name=os.getenv('AWS_DEFAULT_REGION', 'ru-central1'),
    )
    response = s3.get_object(
        Bucket=os.getenv('S3_BUCKET', 'mlops26-course-bucket'),
        Key=os.getenv('S3_LISTINGS_KEY', 'prepared/listings.csv'),
    )
    return pd.read_csv(response['Body']).drop_duplicates()


def split_data(df):
    train = df[df['snapshot_date'] == '2026-03-21']
    valid = df[(df['snapshot_date'] == '2026-06-19') & ~df['listing_id'].isin(train['listing_id'])]
    seen_ids = pd.concat([train['listing_id'], valid['listing_id']])
    test = df[(df['snapshot_date'] == '2026-09-17') & ~df['listing_id'].isin(seen_ids)]
    return train, valid, test


def build_pipeline():
    preprocessing = ColumnTransformer(
        [
            ('numeric', 'passthrough', NUMERIC),
            ('categorical', SimpleImputer(strategy='constant', fill_value='Unknown'), CATEGORICAL),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform='pandas')
    model = CatBoostRegressor(
        iterations=230,
        depth=6,
        learning_rate=0.05,
        loss_function='MAE',
        cat_features=CATEGORICAL,
        random_seed=42,
        thread_count=2,
        verbose=False,
        allow_writing_files=False,
    )
    target_model = TransformedTargetRegressor(regressor=model, func=np.log, inverse_func=np.exp)
    return Pipeline([('preprocessing', preprocessing), ('model', target_model)])


def main():
    train, _, test = split_data(read_listings())
    pipeline = build_pipeline()
    pipeline.fit(train[FEATURES], train['price'])
    prediction = pipeline.predict(test[FEATURES])
    mae = mean_absolute_error(test['price'], prediction)
    rmse = root_mean_squared_error(test['price'], prediction)
    print(f'MAE: {mae:.2f} GBP')
    print(f'RMSE: {rmse:.2f} GBP')

    path = Path(os.getenv('MODEL_PATH', 'artifacts/model.pkl'))
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        pickle.dump(pipeline, file)
    Path(file.name).replace(path)


if __name__ == '__main__':
    main()
