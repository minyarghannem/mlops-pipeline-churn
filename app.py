
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI(title="Churn Prediction API")

# Chargement du modèle, du scaler et des features
MODEL_PATH = "model.joblib"

artifact = joblib.load(MODEL_PATH)

model = artifact["model"]
scaler = artifact["scaler"]
features = artifact["features"]

print("Model loaded successfully")


# Structure des données reçues
class Customer(BaseModel):
    CreditScore: float
    Geography: str
    Gender: str
    Age: float
    Tenure: float
    Balance: float
    NumOfProducts: float
    HasCrCard: int
    IsActiveMember: int
    EstimatedSalary: float


# Route d'accueil
@app.get("/")
def home():
    return {"message": "Churn Prediction API is running"}


# Route de prédiction
@app.post("/predict")
def predict(customer: Customer):
    try:
        # Convertir les données en dictionnaire
        data = customer.model_dump()

        # Créer un DataFrame
        input_data = pd.DataFrame([data])

        # Encodage des variables catégorielles
        input_data = pd.get_dummies(input_data)

        # Conserver les mêmes colonnes que pendant l'entraînement
        input_data = input_data.reindex(
            columns=features,
            fill_value=0
        )

        # Normalisation
        input_scaled = scaler.transform(input_data)

        # Prédiction
        prediction = model.predict(input_scaled)

        return {
            "prediction": int(prediction[0]),
            "result": "Client quitte la banque" if prediction[0] == 1
                      else "Client reste à la banque"
        }

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

