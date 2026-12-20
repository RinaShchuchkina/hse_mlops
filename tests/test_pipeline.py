import numpy as np

from train import FEATURES


def test_preprocessing_fills_missing_room_type(listings, fitted_pipeline):
    rows = listings[FEATURES]
    transformed = fitted_pipeline.named_steps['preprocessing'].transform(rows)
    assert transformed.loc[1, 'room_type'] == 'Unknown'
    assert transformed.columns.tolist() == FEATURES
    assert transformed.shape == rows.shape


def test_predict_returns_one_positive_price_per_row(listings, fitted_pipeline):
    prediction = fitted_pipeline.predict(listings[FEATURES])
    assert prediction.shape == (len(listings),)
    assert np.isfinite(prediction).all()
    assert (prediction > 0).all()


def test_predict_converts_log_price_to_gbp(listings, fitted_pipeline):
    rows = listings[FEATURES]
    transformed = fitted_pipeline.named_steps['preprocessing'].transform(rows)
    regressor = fitted_pipeline.named_steps['model'].regressor_
    np.testing.assert_allclose(fitted_pipeline.predict(rows), np.exp(regressor.predict(transformed)))
