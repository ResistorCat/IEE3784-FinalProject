"""
Utilidades para visualizar características de imágenes.
"""

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import RocCurveDisplay, PrecisionRecallDisplay, classification_report

from pathlib import Path


SAVE_PATH = Path(__file__).parent / "figures"


def save_figure(file_path: Path):
    """
    Guarda la figura actual en la ruta especificada.
    """
    SAVE_PATH.mkdir(parents=True, exist_ok=True)
    plt.savefig(SAVE_PATH / file_path, bbox_inches="tight")
    plt.close()


def visualize_features(X, y, selected_features: tuple | None = None):
    """
    Visualiza las características extraídas utilizando un pairplot de seaborn.
    """
    if selected_features:
        X = X[:, selected_features]
    X_df = pd.DataFrame(X, columns=[f"$X_{i}$" for i in range(X.shape[1])])
    y_df = pd.DataFrame(y, columns=["clase"])
    df = pd.concat([X_df, y_df], axis=1)
    sns.pairplot(df, hue="clase", palette="deep")
    save_figure(Path("feature_visualization.png"))


def visualize_confusion_matrix(confusion_matrix, class_names):
    """
    Visualiza una matriz de confusión utilizando un heatmap de seaborn.
    """
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        confusion_matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.ylabel("Etiqueta verdadera")
    plt.xlabel("Etiqueta predicha")
    plt.title("Matriz de Confusión")
    save_figure(Path("confusion_matrix.png"))


def visualize_roc_curve(model, X_test, y_test):
    """
    Visualiza la curva ROC.
    """
    plt.figure(figsize=(8, 6))
    ax = plt.gca()
    RocCurveDisplay.from_estimator(model, X_test, y_test, ax=ax)
    plt.title("Curva ROC")
    save_figure(Path("roc_curve.png"))


def visualize_precision_recall_curve(model, X_test, y_test):
    """
    Visualiza la curva Precision-Recall.
    """
    plt.figure(figsize=(8, 6))
    ax = plt.gca()
    PrecisionRecallDisplay.from_estimator(model, X_test, y_test, ax=ax)
    plt.title("Curva Precision-Recall")
    save_figure(Path("precision_recall_curve.png"))


def visualize_classification_report(y_true, y_pred, class_names):
    """
    Visualiza el reporte de clasificación como un heatmap.
    """
    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
    df = pd.DataFrame(report).transpose()
    
    # Excluir la fila de 'accuracy' para el heatmap ya que tiene un formato diferente
    # y las filas de promedios si se desea solo las clases
    plt.figure(figsize=(10, 6))
    sns.heatmap(df.iloc[:-1, :-1], annot=True, cmap="Blues", fmt=".2f")
    plt.title("Reporte de Clasificación")
    save_figure(Path("classification_report.png"))
