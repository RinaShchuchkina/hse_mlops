import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel


class Listing(BaseModel):
    latitude: float
    longitude: float
    accommodates: int
    bathrooms: float | None = None
    bedrooms: float | None = None
    beds: float | None = None
    minimum_nights: int | None = None
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = Path(os.getenv('MODEL_PATH', 'artifacts/model.pkl'))
    with path.open('rb') as file:
        app.state.pipeline = pickle.load(file)
    yield


app = FastAPI(lifespan=lifespan)


@app.post('/predict')
def predict(listing: Listing, request: Request):
    row = pd.DataFrame([listing.model_dump()])
    prediction = request.app.state.pipeline.predict(row)[0]
    return {'price_gbp': round(float(prediction), 2)}
