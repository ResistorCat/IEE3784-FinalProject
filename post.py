"""
Utilidades para post-procesamiento de características
"""

import numpy as np

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.neighbors import KNeighborsClassifier
from sklearn.decomposition import PCA


def clean_features(X: np.ndarray) -> tuple[np.ndarray, SimpleImputer]:
    """
    Limpia el array de características reemplazando NaNs e Infs por la media de la característica.
    """
    imputer = SimpleImputer(strategy="mean")
    X_clean = imputer.fit_transform(X)
    print(
        "- Características limpiadas. Valores NaN/Inf reemplazados por la media de la característica."
    )
    return X_clean, imputer


def normalize_features(X: np.ndarray) -> tuple[np.ndarray, StandardScaler]:
    """
    Normaliza las características para que tengan media 0 y desviación estándar 1.
    """

    scaler = StandardScaler()
    X_norm = scaler.fit_transform(X)

    print("- Características normalizadas (media 0, desviación estándar 1).")
    return X_norm, scaler


from sklearn.model_selection import StratifiedKFold

def sfs_features(
    X: np.ndarray,
    y: np.ndarray,
    n_features: int,
    knn_neighbors: int = 3,
    seed: int = 42,
) -> tuple[np.ndarray, SequentialFeatureSelector]:
    """
    Selección secuencial de características (SFS) para seleccionar las características más relevantes.
    """
    knn = KNeighborsClassifier(n_neighbors=knn_neighbors)
    
    # Usar un CV determinista
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    
    sfs_selector = SequentialFeatureSelector(
        knn,
        n_features_to_select=n_features,
        direction="forward",
        scoring="accuracy",
        cv=cv,
        n_jobs=1,  # n_jobs=1 para garantizar determinismo absoluto
    )
    X_sfs = sfs_selector.fit_transform(X, y)

    print(
        f"- Selección de características completada: {X_sfs.shape[1]} características seleccionadas."
    )
    return X_sfs, sfs_selector


def pca_features(X: np.ndarray, pca_variance: float = 0.95, seed: int = 42) -> tuple[np.ndarray, PCA]:
    """
    Análisis de componentes principales (PCA) para reducir la dimensionalidad de las características.
    """
    pca_model = PCA(n_components=pca_variance, random_state=seed)
    X_pca = pca_model.fit_transform(X)

    print(
        f"- PCA con varianza {pca_variance} completado: {X_pca.shape[1]} componentes retenidas."
    )
    return X_pca, pca_model
