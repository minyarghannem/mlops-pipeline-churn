"""
model_pipeline.py
Pipeline ML modulaire pour la prédiction du churn client.
"""

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import mlflow
import mlflow.sklearn

# On utilise SQLite car c'est ce que votre interface MLflow utilise (d'après vos logs)
# Si vous lancez "mlflow server" au lieu de "mlflow ui", vous pouvez remettre l'URL http.
mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("churn_prediction")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

def prepare_data(filepath: str, test_size: float = 0.2, random_state: int = 42):
    """
    Charge, nettoie, encode, splitte et normalise les données.
    """
    print(f"\n--- 1. Préparation des données ({filepath}) ---")
    df = pd.read_csv(filepath)

    # Suppression des colonnes inutiles
    cols_to_drop = ["RowNumber", "CustomerId", "Surname"]
    df = df.drop(columns=[c for c in cols_to_drop if c in df.columns], errors='ignore')

    # Encodage des variables catégorielles (One-Hot Encoding)
    df = pd.get_dummies(df, columns=["Geography", "Gender"], drop_first=True)
    
    # Séparation X et y
    X = df.drop(columns=["Exited"])
    y = df["Exited"]

    # Split (avec stratify pour garder les proportions)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # Normalisation
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    features = X.columns.tolist()
    print(f"Données prêtes : {X_train_scaled.shape[0]} lignes d'entraînement, {X_test_scaled.shape[0]} lignes de test.")
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, features


def train_model(X_train, y_train):
    """
    Entraîne le modèle LinearSVC.
    """
    print("\n--- 2. Entraînement du modèle ---")
    params = {"random_state": 42, "max_iter": 10000}
    model = LinearSVC(**params)
    model.fit(X_train, y_train)

    # MLflow logs (nécessite un run actif, géré dans run_training)
    mlflow.log_params(params)
    mlflow.log_param("model_type", "LinearSVC")

    print("Entraînement terminé !")
    return model


def evaluate_model(model, X_test, y_test):
    """
    Évalue le modèle sur le jeu de test.
    """
    print("\n--- 3. Évaluation du modèle ---")
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"Accuracy : {acc:.4f}")
    print("\nRapport de classification :\n", classification_report(y_test, y_pred))
    print("Matrice de confusion :\n", confusion_matrix(y_test, y_pred))

    # MLflow : métriques
    report = classification_report(y_test, y_pred, output_dict=True)
    mlflow.log_metric("accuracy", acc)
    mlflow.log_metric("precision_churn", report["1"]["precision"])
    mlflow.log_metric("recall_churn", report["1"]["recall"])
    mlflow.log_metric("f1_churn", report["1"]["f1-score"])

    # MLflow : matrice de confusion en image
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
    plt.title("Matrice de confusion")
    plt.savefig("confusion_matrix.png")
    plt.close()
    mlflow.log_artifact("confusion_matrix.png", artifact_path="plots")

    # MLflow : modèle
    mlflow.sklearn.log_model(model, "model")

    return acc


def save_model(model, scaler, features, path: str = "model.joblib"):
    """
    Sauvegarde le modèle, le scaler et les features avec joblib.
    """
    print(f"\n--- 4. Sauvegarde du modèle dans '{path}' ---")
    joblib.dump({"model": model, "scaler": scaler, "features": features}, path)
    mlflow.log_artifact(path)
    print("Modèle sauvegardé avec succès !")


def load_model(path: str = "model.joblib"):
    """
    Charge un modèle sauvegardé.
    """
    print(f"\n--- Chargement du modèle depuis '{path}' ---")
    data = joblib.load(path)
    return data["model"], data["scaler"], data["features"]


# Ajout d'une fonction principale pour orchestrer le tout et englober MLflow
def run_training():
    """
    Fonction principale qui exécute tout le pipeline dans un run MLflow.
    """
    with mlflow.start_run(run_name="LinearSVC_Pipeline"):
        # 1. Préparation
        X_train, X_test, y_train, y_test, scaler, features = prepare_data("Churn_Modelling.csv")
        
        # 2. Entraînement
        model = train_model(X_train, y_train)
        
        # 3. Évaluation
        evaluate_model(model, X_test, y_test)
        
        # 4. Sauvegarde
        save_model(model, scaler, features)
