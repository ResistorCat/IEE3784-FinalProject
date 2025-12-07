"""
Utilidades para la clasificación de datos.
"""

import numpy as np

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    make_scorer,
)
from sklearn.model_selection import cross_validate, StratifiedKFold
from tqdm import tqdm


def evaluate_model(x_train, y_train, x_test, y_test, model) -> dict:
    """
    Clasifica los datos utilizando el modelo proporcionado y evalúa su rendimiento en el conjunto de testing.
    Retorna un diccionario con las métricas de evaluación.
    """
    # Entrenar el modelo
    model.fit(x_train, y_train)

    # Evaluar el modelo en el conjunto de testing
    y_pred = model.predict(x_test)
    
    # Intentar obtener probabilidades para ROC AUC
    y_prob = None
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(x_test)[:, 1]  # Probabilidad de la clase positiva
    elif hasattr(model, "decision_function"):
        y_prob = model.decision_function(x_test)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average="weighted", zero_division=0),
        "recall": recall_score(y_test, y_pred, average="weighted", zero_division=0),
        "f1": f1_score(y_test, y_pred, average="weighted", zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "classification_report": classification_report(y_test, y_pred, zero_division=0),
    }

    if y_prob is not None and len(np.unique(y_test)) == 2:
        metrics["roc_auc"] = roc_auc_score(y_test, y_prob)
    
    return metrics


def benchmark_models(model_definitions, x_train, y_train, num_folds=10) -> dict:
    """
    Evalúa múltiples modelos de clasificación y devuelve sus precisiones.
    """

    print(
        f"- Evaluando modelos de clasificación con validación cruzada ({num_folds}-fold)..."
    )
    results = {}
    for model_name, model_func in tqdm(model_definitions.items()):
        model = model_func()
        results[model_name] = cross_validate_model(
            model, x_train, y_train, num_folds=num_folds
        )

    # Ordenar resultados por precisión media descendente
    results = dict(
        sorted(results.items(), key=lambda item: item[1]["test_accuracy"].mean(), reverse=True)
    )
    return results


def cross_validate_model(model, X, y, num_folds=10) -> dict:
    """
    Realiza validación cruzada en el modelo proporcionado y devuelve las métricas.
    """

    # 1. Configurar el cross-validation estratificado
    skf = StratifiedKFold(n_splits=num_folds, shuffle=True, random_state=42)

    # 2. Definir métricas a evaluar
    scoring = {
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, average="weighted", zero_division=0),
        "recall": make_scorer(recall_score, average="weighted", zero_division=0),
        "f1": make_scorer(f1_score, average="weighted", zero_division=0),
    }

    # 3. Realizar la validación cruzada
    scores = cross_validate(model, X, y, cv=skf, scoring=scoring, n_jobs=-1)

    # 4. Calcular estadísticas
    results = {}
    for metric in scoring.keys():
        key = f"test_{metric}"
        results[key] = scores[key]
        results[f"mean_{metric}"] = np.mean(scores[key])
        results[f"std_{metric}"] = np.std(scores[key])

    return results
