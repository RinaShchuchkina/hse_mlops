import pickle

import numpy as np

import train
from train import FEATURES


def test_training_saves_pipeline_with_same_predictions(listings, tmp_path, monkeypatch):
    model = train.build_pipeline().set_params(model__regressor__iterations=3)
    path = tmp_path / 'artifacts' / 'model.pkl'
    monkeypatch.setenv('MODEL_PATH', str(path))
    monkeypatch.setattr(train, 'read_listings', lambda: listings)
    monkeypatch.setattr(train, 'build_pipeline', lambda: model)
    train.main()

    with path.open('rb') as file:
        loaded = pickle.load(file)
    rows = listings[FEATURES]
    np.testing.assert_array_equal(loaded.predict(rows), model.predict(rows))
