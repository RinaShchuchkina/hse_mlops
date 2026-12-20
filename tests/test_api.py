import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api import app


def test_api_matches_pipeline(client, valid_row, fitted_pipeline):
    response = client.post('/predict', json=valid_row)
    expected = fitted_pipeline.predict(pd.DataFrame([valid_row]))[0]
    assert response.status_code == 200
    assert response.json() == {'price_gbp': round(float(expected), 2)}


@pytest.mark.parametrize('field', [
    'latitude', 'longitude', 'accommodates', 'neighbourhood_cleansed', 'property_type', 'room_type',
])
def test_missing_required_field_returns_422(client, valid_row, field):
    del valid_row[field]
    response = client.post('/predict', json=valid_row)
    assert response.status_code == 422
    assert any(error['loc'] == ['body', field] for error in response.json()['detail'])


def test_missing_optional_beds_returns_price(client, valid_row):
    del valid_row['beds']
    response = client.post('/predict', json=valid_row)
    assert response.status_code == 200
    assert response.json()['price_gbp'] > 0


def test_invalid_guest_count_returns_422(client, valid_row):
    valid_row['accommodates'] = 'two'
    assert client.post('/predict', json=valid_row).status_code == 422


def test_missing_model_stops_startup(tmp_path, monkeypatch):
    monkeypatch.setenv('MODEL_PATH', str(tmp_path / 'missing.pkl'))
    with pytest.raises(FileNotFoundError):
        with TestClient(app):
            pass
