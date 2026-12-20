import pickle

import numpy as np
import pandas as pd
import pytest

from fastapi.testclient import TestClient

from api import app
from train import FEATURES, build_pipeline, split_data


@pytest.fixture
def listings():
    return pd.DataFrame({
        'listing_id': [1, 2, 1, 3, 2, 3, 4],
        'snapshot_date': ['2026-03-21'] * 2 + ['2026-06-19'] * 2 + ['2026-09-17'] * 3,
        'latitude': [51.5] * 7,
        'longitude': [-0.12] * 7,
        'accommodates': [2, 4, 2, 3, 4, 3, 2],
        'bathrooms': [1] * 7,
        'bedrooms': [1, 2, 1, 1, 2, 1, 1],
        'beds': [1, 2, 1, 2, 2, 2, 1],
        'minimum_nights': [2] * 7,
        'neighbourhood_cleansed': ['Westminster'] * 7,
        'property_type': ['Flat'] * 7,
        'room_type': ['Private room', np.nan, 'Private room', 'Entire home', np.nan, 'Entire home', 'Private room'],
        'price': [100, 160, 105, 140, 165, 145, 110],
    })


@pytest.fixture
def fitted_pipeline(listings):
    model = build_pipeline().set_params(model__regressor__iterations=3)
    train, _, _ = split_data(listings)
    return model.fit(train[FEATURES], train['price'])


@pytest.fixture
def model_path(fitted_pipeline, tmp_path):
    path = tmp_path / 'model.pkl'
    with path.open('wb') as file:
        pickle.dump(fitted_pipeline, file)
    return path


@pytest.fixture
def client(model_path, monkeypatch):
    monkeypatch.setenv('MODEL_PATH', str(model_path))
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def valid_row(listings):
    return listings.loc[0, FEATURES].to_dict()
