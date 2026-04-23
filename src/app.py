from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np
import os

app = FastAPI(title="ML Deployment API", description="API for Iris Classification", version="1.0")

# Define the input data model
class IrisInput(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

# Load the model
MODEL_PATH = "models/model.joblib"

@app.on_event("startup")
def load_model():
    if not os.path.exists(MODEL_PATH):
        # In a real pipeline, we'd pull from MLflow Registry
        # For this demo, we assume the model is baked into the image or volume
        raise RuntimeError(f"Model not found at {MODEL_PATH}. Please run training first.")
    global model
    model = joblib.load(MODEL_PATH)

@app.get("/")
def read_root():
    return {"message": "Iris Classification API is running"}

@app.post("/predict")
def predict(data: IrisInput):
    try:
        features = np.array([[data.sepal_length, data.sepal_width, data.petal_length, data.petal_width]])
        prediction = model.predict(features)
        
        # Mapping numeric prediction to class names
        class_names = ["Setosa", "Versicolour", "Virginica"]
        predicted_class = class_names[int(prediction[0])]
        
        return {
            "prediction": int(prediction[0]),
            "class_name": predicted_class
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
