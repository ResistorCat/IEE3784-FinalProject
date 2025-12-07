"""
Proyecto - Clasificador de Metástasis de Cáncer de Mama

* Autor: Francisco Arenas
* Curso: Procesamiento Avanzado de Imágenes (IEE3784) - UC 2025-2
"""

import pandas as pd
from pathlib import Path

from data import prepare_dataset, save_features_checkpoint, load_features_checkpoint
from features import extract_features
from post import clean_features, normalize_features, sfs_features, pca_features
from classifier import benchmark_models, evaluate_model
from visualization import (
    visualize_features,
    visualize_confusion_matrix,
    visualize_roc_curve,
    visualize_precision_recall_curve,
    visualize_classification_report,
)

from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC


# Seed para reproducibilidad
SEED = 42

# Definición de rutas de datos
FILE_DIR = Path(__file__).parent
RAW_DATA_DIR = FILE_DIR / "data" / "raw"
PROCESSED_DATA_DIR = FILE_DIR / "data" / "processed"
CHECKPOINT_DIR = FILE_DIR / "data" / "checkpoints"

# Definición de modelos disponibles para clasificación
AVAILABLE_MODELS = {
    "KNN (k=3)": lambda: KNeighborsClassifier(n_neighbors=3, n_jobs=-1),
    "KNN (k=5)": lambda: KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
    "KNN (k=7)": lambda: KNeighborsClassifier(n_neighbors=7, n_jobs=-1),
    "Random Forest (100 trees)": lambda: RandomForestClassifier(
        n_estimators=100, random_state=SEED, n_jobs=-1
    ),
    "Random Forest (200 trees)": lambda: RandomForestClassifier(
        n_estimators=200, random_state=SEED, n_jobs=-1
    ),
    "SVM (RBF kernel)": lambda: SVC(
        kernel="rbf", C=1.0, gamma="scale", random_state=SEED,
    ),
    "SVM (Linear kernel)": lambda: SVC(
        kernel="linear", C=1.0, gamma="scale", random_state=SEED
    ),
    "SVM (Poly kernel)": lambda: SVC(
        kernel="poly", C=1.0, gamma="scale", random_state=SEED
    ),
    "SVM (Sigmoid kernel)": lambda: SVC(
        kernel="sigmoid", C=1.0, gamma="scale", random_state=SEED
    )
}


def main():
    # Paso 1: Preparar el dataset
    if input("¿(Re)generar dataset? (s/n): ").strip().lower() == "s":
        print("\n>>>>> Preparando el dataset <<<<<")
        prepare_dataset(
            raw_data_dir=RAW_DATA_DIR,
            processed_data_dir=PROCESSED_DATA_DIR,
            seed=SEED,
            testing_ratio=0.2,
        )

    # Paso 2: Extracción de características
    if input("¿Extraer características? (s/n): ").strip().lower() == "s":
        print("\n>>>>> Extrayendo características <<<<<")
        x_train, y_train = extract_features(
            images_dir=PROCESSED_DATA_DIR / "train", seed=SEED
        )
        x_test, y_test = extract_features(
            images_dir=PROCESSED_DATA_DIR / "val", seed=SEED
        )
        save_features_checkpoint(
            x=x_train,
            y=y_train,
            checkpoint_dir=CHECKPOINT_DIR,
            file_name="raw_train.npz",
        )
        save_features_checkpoint(
            x=x_test,
            y=y_test,
            checkpoint_dir=CHECKPOINT_DIR,
            file_name="raw_test.npz",
        )

    # Paso 3: Post-procesamiento de características
    if input("¿Post-procesar características? (s/n): ").strip().lower() == "s":
        print("\n>>>>> Post-procesando características <<<<<")
        x_train, y_train = load_features_checkpoint(CHECKPOINT_DIR / "raw_train.npz")
        x_test, y_test = load_features_checkpoint(CHECKPOINT_DIR / "raw_test.npz")

        x_train_clean, trained_cleaner = clean_features(x_train)
        x_train_norm, trained_normalizer = normalize_features(x_train_clean)
        x_train_sfs, trained_selector = sfs_features(
            x_train_norm, y_train, n_features=5, knn_neighbors=3, seed=SEED
        )
        x_train_pca, trained_transformer = pca_features(
            x_train_sfs, pca_variance=0.95, seed=SEED
        )

        x_test_clean = trained_cleaner.transform(x_test)
        x_test_norm = trained_normalizer.transform(x_test_clean)
        x_test_sfs = trained_selector.transform(x_test_norm)
        x_test_pca = trained_transformer.transform(x_test_sfs)
        save_features_checkpoint(
            x=x_train_pca,
            y=y_train,
            checkpoint_dir=CHECKPOINT_DIR,
            file_name="processed_train.npz",
        )
        save_features_checkpoint(
            x=x_test_pca,
            y=y_test,
            checkpoint_dir=CHECKPOINT_DIR,
            file_name="processed_test.npz",
        )

    # Paso 4: Evaluación de clasificadores y selección del mejor
    print("\n>>>>> Evaluando clasificadores (Cross-Validation) <<<<<")
    x_train_loaded, y_train_loaded = load_features_checkpoint(
        CHECKPOINT_DIR / "processed_train.npz"
    )

    # Visualizar las primeras 3 características (útil si es PCA)
    if x_train_loaded.shape[1] >= 3:
        print("Visualizando características (primeras 3)...")
        visualize_features(x_train_loaded, y_train_loaded, selected_features=(0, 1, 2))

    results = benchmark_models(
        AVAILABLE_MODELS,
        x_train_loaded,
        y_train_loaded,
        num_folds=10,
    )

    # Crear DataFrame con resultados
    results_data = []
    for model_name, model_results in results.items():
        results_data.append(
            {
                "Modelo": model_name,
                "Precisión": model_results["mean_accuracy"],
                "Std": model_results["std_accuracy"],
            }
        )

    results_df = pd.DataFrame(results_data).sort_values(by="Precisión", ascending=False)

    # Formatear para visualización
    print("\nResultados de Validación Cruzada:")
    display_df = results_df.copy()
    display_df["Precisión"] = display_df["Precisión"].apply(lambda x: f"{x:.2%}")
    display_df["Std"] = display_df["Std"].apply(lambda x: f"{x:.2%}")
    print(display_df.to_string(index=False))

    best_model = results_df.iloc[0]["Modelo"]
    print(f"\n==> Mejor modelo seleccionado: {best_model}")

    # Paso 5: Evaluación final en el conjunto de test
    print("\n>>>>> Evaluación final en el conjunto de test <<<<<")
    x_train_final, y_train_final = load_features_checkpoint(
        CHECKPOINT_DIR / "processed_train.npz"
    )
    x_test_final, y_test_final = load_features_checkpoint(
        CHECKPOINT_DIR / "processed_test.npz"
    )
    best_model_instance = AVAILABLE_MODELS[best_model]()
    metrics = evaluate_model(
        x_train_final, y_train_final, x_test_final, y_test_final, best_model_instance
    )

    print(f"\nResultados Finales en Test ({best_model}):")
    final_metrics = {
        "Accuracy": [f"{metrics['accuracy']:.2%}"],
        "Precision": [f"{metrics['precision']:.4f}"],
        "Recall": [f"{metrics['recall']:.4f}"],
        "F1 Score": [f"{metrics['f1']:.4f}"],
        "ROC AUC": [
            f"{metrics.get('roc_auc', 0):.4f}" if "roc_auc" in metrics else "-"
        ],
    }
    print(pd.DataFrame(final_metrics).to_string(index=False))

    print("\nMatriz de Confusión:")
    cm_df = pd.DataFrame(
        metrics["confusion_matrix"],
        index=["Real 0", "Real 1"],
        columns=["Pred 0", "Pred 1"],
    )
    print(cm_df)

    # Visualizaciones
    # Asumimos clases 0 y 1, ajustar si es necesario
    class_names = ["Clase 0: No Metastásico", "Clase 1: Metastásico"]

    visualize_confusion_matrix(metrics["confusion_matrix"], class_names)

    # Obtener predicciones para el reporte gráfico
    y_pred_final = best_model_instance.predict(x_test_final)
    visualize_classification_report(y_test_final, y_pred_final, class_names)

    # Visualizar curvas si es un problema binario
    if len(class_names) == 2:
        visualize_roc_curve(best_model_instance, x_test_final, y_test_final)
        visualize_precision_recall_curve(
            best_model_instance, x_test_final, y_test_final
        )


if __name__ == "__main__":
    main()
