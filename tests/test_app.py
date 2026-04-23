import pytest
from fastapi.testclient import TestClient
from src.app import app
import os
import joblib
from sklearn.ensemble import RandomForestClassifier

# Setup for testing
@pytest.fixture(scope="module")
def client():
    # Ensure a model exists for the test client to start
    if not os.path.exists("models/model.joblib"):
        os.makedirs("models", exist_ok=True)
        # Create a dummy model for testing if none exists
        model = RandomForestClassifier()
        from sklearn.datasets import load_iris
        data = load_iris()
        model.fit(data.data, data.target)
        joblib.dump(model, "models/model.joblib")
    
    with TestClient(app) as c:
        yield c

def test_read_root(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"message": "Iris Classification API is running"}

def test_predict(client):
    payload = {
        "sepal_length": 5.1,
        "sepal_width": 3.5,
        "petal_length": 1.4,
        "petal_width": 0.2
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "prediction" in data
    assert "class_name" in data
    assert data["class_name"] in ["Setosa", "Versicolour", "Virginica"]
