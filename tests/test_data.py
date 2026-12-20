from io import BytesIO
from unittest.mock import patch

import pandas as pd

from train import read_listings, split_data


def test_read_listings(listings, monkeypatch):
    monkeypatch.setenv('S3_BUCKET', 'test-bucket')
    monkeypatch.setenv('S3_LISTINGS_KEY', 'listings.csv')
    csv = pd.concat([listings, listings.iloc[:1]]).to_csv(index=False)

    with patch('train.boto3.client') as client:
        get_object = client.return_value.get_object
        get_object.return_value = {'Body': BytesIO(csv.encode())}
        result = read_listings()

    get_object.assert_called_once_with(Bucket='test-bucket', Key='listings.csv')
    pd.testing.assert_frame_equal(result.reset_index(drop=True), listings)


def test_split_data(listings):
    train, valid, test = split_data(listings)
    assert train['listing_id'].tolist() == [1, 2]
    assert valid['listing_id'].tolist() == [3]
    assert test['listing_id'].tolist() == [4]
