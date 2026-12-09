import subprocess
import argparse
import sys
import mlflow

from prefect import flow, task
from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)

# Configuration globale de MLflow (doit correspondre à votre interface)
mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("churn_prediction")

# ==========================================
# TÂCHES (TASKS)
# ==========================================

@task
def git_pull():
    """Récupère la dernière version du code depuis le dépôt distant."""
    print("--- Mise à jour du code depuis Git ---")
    result = subprocess.run(
        ["git", "pull"], capture_output=True, text=True, check=False
    )
    print(result.stdout)
    if result.stderr:
        print(result.stderr)

@task
def install_dependencies():
    print("Installation des dépendances...")
    subprocess.run(["pip", "install", "-r", "requirements.txt"], check=True)

@task
def check_quality():
    print("Vérification de la qualité avec flake8...")
    subprocess.run(
        [
            "flake8",
            "model_pipeline.py",
            "main.py",
            "pipeline_prefect.py",
            "--max-line-length=88",
            "--extend-ignore=E203",
        ],
        check=False,
    )

@task
def check_security():
    print("Vérification de la sécurité avec bandit...")
    subprocess.run(
        ["bandit", "-r", "model_pipeline.py", "main.py", "pipeline_prefect.py"],
        check=False,
    )

@task
def run_unit_tests():
    print("Exécution des tests unitaires...")
    subprocess.run(["pytest", "test_model.py"], check=True)

@task
def task_prepare_data(filepath):
    print("Préparation des données...")
    return prepare_data(filepath)

@task
def task_train_model(X_train, y_train):
    print("Entraînement du modèle...")
    return train_model(X_train, y_train)

@task
def task_save_model(model, scaler, features):
    print("Sauvegarde du modèle...")
    save_model(model, scaler, features)

@task
def task_load_model():
    print("Chargement du modèle...")
    return load_model()

@task
def task_evaluate_model(model, X_test, y_test):
    print("Évaluation du modèle...")
    return evaluate_model(model, X_test, y_test)

@task
def start_api():
    subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app:app",
            "--host",
            "0.0.0.0",
            "--port",
            "8000",
        ]
    )
    print("FastAPI started successfully")


# ==========================================
# FLOWS
# ==========================================

@flow(name="code")
def code_flow():
    """Flow pour les vérifications de code"""
    install_dependencies()
    # format_code() # Retiré car la fonction n'était pas définie
    check_quality()
    check_security()
    run_unit_tests()

@flow(name="train")
def train_flow():
    """Flow pour préparer les données et entraîner"""
    with mlflow.start_run(run_name="Prefect_Train_Run"):
        # 1. Préparation (on récupère les 6 variables)
        X_train, X_test, y_train, y_test, scaler, features = task_prepare_data("Churn_Modelling.csv")
        
        # 2. Entraînement
        model = task_train_model(X_train, y_train)
        
        # 3. Évaluation (Manquait dans votre code !)
        task_evaluate_model(model, X_test, y_test)
        
        # 4. Sauvegarde
        task_save_model(model, scaler, features)

@flow(name="evaluate")
def evaluate_flow():
    """Flow pour charger et évaluer le modèle"""
    with mlflow.start_run(run_name="Prefect_Evaluate_Run"):
        # On récupère les 6 variables (on ignore scaler et features avec _)
        X_train, X_test, y_train, y_test, _, _ = task_prepare_data("Churn_Modelling.csv")
        model = task_load_model()
        task_evaluate_model(model, X_test, y_test)

@flow(name="all")
def all_flow():
    """Flow global qui exécute tout"""
    # Étape 0 - Récupération du code depuis Git
    git_pull()

    # Ensuite, on lance le reste du pipeline
    code_flow()

    # Puis l'entraînement complet
    with mlflow.start_run(run_name="Prefect_All_Flow_Run"):
        X_train, X_test, y_train, y_test, scaler, features = task_prepare_data("Churn_Modelling.csv")
        model = task_train_model(X_train, y_train)
        task_evaluate_model(model, X_test, y_test)
        task_save_model(model, scaler, features)

@flow(name="api")
def api():
    start_api()


# ==========================================
# EXÉCUTION VIA CLI
# ==========================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline Prefect")
    parser.add_argument(
        "--flow",
        type=str,
        choices=["all", "train", "evaluate", "code", "api"],
        required=True,
        help="Choix du flow à exécuter",
    )
    args = parser.parse_args()

    if args.flow == "all":
        all_flow()
    elif args.flow == "train":
        train_flow()
    elif args.flow == "evaluate":
        evaluate_flow()
    elif args.flow == "code":
        code_flow()
    elif args.flow == "api":
        api()
