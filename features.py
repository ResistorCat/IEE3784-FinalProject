"""
Utilidades para extraer características
"""

import skimage as ski
import numpy as np

from pathlib import Path
from tqdm import tqdm


def extract_features(images_dir: Path, seed: int = 42) -> tuple:
    """
    Función para extraer características de las imágenes procesadas.
    """
    # 1. Listar imágenes (ordenadas para reproducibilidad)
    print(f"Extrayendo características de imágenes en {images_dir}...")
    files = sorted(list(images_dir.rglob("*.png")))
    n_images = len(files)

    # 2. Seleccionar parámetros de extracción
    parameters = {
        "hough_transform": {
            "n_bins": 10,  # Número de bins para el histograma de ángulos
            "sigma": 2.0,  # Desviación estándar para el filtro Canny
            "threshold": 10,  # Umbral de votos para Hough Probabilístico
            "line_length": 80,  # Longitud mínima de línea
            "line_gap": 10,  # Brecha máxima entre segmentos
            "seed": seed,  # Semilla para reproducibilidad
        },
    }
    n_features = parameters["hough_transform"]["n_bins"] + 1  # +1 para el conteo total de líneas

    # 3. Extraer características
    X = np.zeros((n_images, n_features))
    y = np.zeros((n_images,), dtype=int)

    for t, file in enumerate(tqdm(files)):
        img = ski.io.imread(file)
        hough_transform_features = hough_transform_feature_extraction(
            img,
            **parameters["hough_transform"],
        )
        X[t, :] = hough_transform_features
        y[t] = int(file.parent.name)

    return X, y


def hough_transform_feature_extraction(
    image: np.ndarray,
    n_bins=12,
    sigma=2.0,
    threshold=10,
    line_length=100,
    line_gap=10,
    seed=None,
) -> np.ndarray:
    """
    Función para extraer características usando la Transformada de Hough Probabilística.
    Retorna un histograma de los ángulos de las rectas detectadas y el conteo total.
    """
    # 1. Preprocesamiento
    if len(image.shape) == 3:
        gray_img = ski.color.rgb2gray(image)
    elif len(image.shape) == 2:
        gray_img = image
    else:
        raise ValueError("La imagen debe ser en escala de grises o RGB.")

    # 2. Detección de bordes
    edges = ski.feature.canny(gray_img, sigma=sigma)

    # 3. Transformada de Hough Probabilística
    lines = ski.transform.probabilistic_hough_line(
        edges,
        threshold=threshold,
        line_length=line_length,
        line_gap=line_gap,
        rng=seed,
    )

    if not lines:
        # No se detectaron líneas
        return np.zeros(n_bins + 1)

    # 4. Calcular ángulos de las rectas
    angles = []
    for p0, p1 in lines:
        dx = p1[0] - p0[0]
        dy = p1[1] - p0[1]
        # Calcular ángulo en radianes [-pi, pi]
        angle = np.arctan2(dy, dx)
        # Mapear a [-pi/2, pi/2] para ignorar dirección
        if angle > np.pi / 2:
            angle -= np.pi
        elif angle <= -np.pi / 2:
            angle += np.pi
        angles.append(angle)

    # 5. Histograma de ángulos
    # Usamos el rango [-pi/2, pi/2]
    hist, _ = np.histogram(angles, bins=n_bins, range=(-np.pi / 2, np.pi / 2))
    
    # Retornar histograma y conteo total
    features = np.hstack([hist.astype(float), [len(lines)]])
    return features
