# -*- coding: utf-8 -*-

import pandas as pd
from pycaret.classification import load_model, predict_model
from fastapi import FastAPI
import uvicorn
from pydantic import create_model

# Create the app
app = FastAPI()

# Load trained Pipeline
model = load_model("f1_podium_prediction_api")

# Create input/output pydantic models
input_model = create_model("f1_podium_prediction_api_input", **{'AvgAirTemp': 22.20307731628418, 'AvgTrackTemp': 32.922306060791016, 'MaxSpeed': 333.0, 'TyreLifeMax': 32.0, 'Team_PitSpeed': 2.5999999046325684, 'TeamName': 'Mercedes'})
output_model = create_model("f1_podium_prediction_api_output", prediction=1)


# Define predict function
@app.post("/predict", response_model=output_model)
def predict(data: input_model):
    data = pd.DataFrame([data.dict()])
    predictions = predict_model(model, data=data)
    return {"prediction": predictions["prediction_label"].iloc[0]}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
