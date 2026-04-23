# MLOps CI/CD Pipeline Demo

This project demonstrates a complete MLOps pipeline for an Iris Classification model.

## Pipeline Architecture
1. **Version Control**: Git/GitHub
2. **CI**: GitHub Actions runs unit tests on every push.
3. **Data & Preprocessing**: Handled in `src/train.py` using scikit-learn.
4. **Training & Tracking**: MLflow logs experiments, metrics, and model versions.
5. **API Development**: FastAPI provides a REST endpoint for predictions.
6. **Containerization**: Docker builds a production-ready image.
7. **CD**: GitHub Actions builds and (conceptually) pushes the image for deployment.

## Project Structure
- `src/`: Core logic (training, inference API).
- `tests/`: Automated tests for the API.
- `.github/workflows/`: CI/CD pipeline definition.
- `Dockerfile`: Container specification.
- `requirements.txt`: Python dependencies.

## Local Development

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the Model
```bash
python src/train.py
```
This will create a `mlruns/` directory (MLflow) and a `models/model.joblib` file.

### 3. Run the API Locally
```bash
uvicorn src.app:app --reload
```
Visit `http://localhost:8000/docs` to test the API.

### 4. Build Docker Image
```bash
docker build -t ml-api .
docker run -p 8000:8000 ml-api
```

## GitHub Actions
The pipeline is defined in `.github/workflows/main.yml`. It triggers on every push to the `main` branch.
