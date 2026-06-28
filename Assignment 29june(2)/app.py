from fastapi import FastAPI
from pydantic import BaseModel
import joblib
from sklearn.datasets import load_iris

app = FastAPI()

model = joblib.load("iris_model.pkl")
iris = load_iris()

class Flower(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

@app.get("/")
def home():
    return {"message": "Welcome"}

@app.post("/predict")
def predict(flower: Flower):

    result = model.predict([[
        flower.sepal_length,
        flower.sepal_width,
        flower.petal_length,
        flower.petal_width
    ]])

    return {
        "prediction": iris.target_names[result[0]]
    }