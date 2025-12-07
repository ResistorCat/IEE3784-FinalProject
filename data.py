"""
Utilides para procesar y cargar datos.
"""

import cv2
import nd2
import shutil
import tifffile
import numpy as np

from aicspylibczi import CziFile
from splitfolders import fixed
from pathlib import Path
from tqdm import tqdm


def normalize_to_8bit(img_array: np.ndarray) -> np.ndarray:
    """
    Transforma imágenes .nd2/.czi de 16-bits a 8-bits (0-255) para formato PNG.
    """
    if img_array.dtype == np.uint8:
        return img_array

    # Normalización Min-Max
    img_float = img_array.astype(float)
    min_val = np.min(img_float)
    max_val = np.max(img_float)

    if max_val - min_val == 0:
        return np.zeros(img_array.shape, dtype=np.uint8)

    img_norm = (img_float - min_val) / (max_val - min_val)
    return (img_norm * 255).astype(np.uint8)


def convert_to_png(file_path: Path) -> tuple[bool, np.ndarray | str]:
    """
    Procesa un archivo individual y lo convierte a formato PNG de 8-bits.
    """
    extension = file_path.suffix.lower()
    img = None

    try:
        # 1. Cargar según formato
        if extension == ".nd2":
            volume = nd2.imread(file_path)
            # Si tiene más de 2 dimensiones, tomamos la proyección máxima
            if volume.ndim > 2:
                img = np.max(volume, axis=0)
            else:
                img = volume

        elif extension == ".czi":
            czi = CziFile(file_path)
            # Por defecto leemos el plano (b=0)
            img_data = czi.read_image(b=0)
            # Eliminar dimensiones extra si existen
            img = img_data[0].squeeze()

        elif extension in [".tif", ".tiff"]:
            img = tifffile.imread(file_path)

        elif extension == ".jpg":
            img = cv2.imread(str(file_path), cv2.IMREAD_UNCHANGED)

        # 2. Validación
        if img is None:
            return False, "No se pudo leer la imagen"

        # 3. Manejo de dimensiones extra
        if img.ndim > 2:
            # Si es RGB, OpenCV lo maneja. Si es (C, H, W), hay que transponer.
            if img.shape[0] < 10:  # Heurística: probablemente canales primero
                img = np.max(img, axis=0)  # Aplanamos canales con Max Projection

        # 4. Normalizar y Guardar
        img_8bit = normalize_to_8bit(img)
        return True, img_8bit

    except Exception as e:
        return False, str(e)


def get_class_index(file_path: Path, raw_data_dir: Path) -> int:
    """
    Determina la clase de la imagen basada en el nombre del archivo.
    Retorna:
    - 0: Sin metástasis / Control sano
    - 1: Con metástasis / Control no sano
    """
    parent_dir = file_path.parent
    while parent_dir != raw_data_dir:
        parent_name = parent_dir.name
        if parent_name in ["No metastaásico", "negativo"]:
            return 0
        elif parent_name in ["Metastásico", "positivo"]:
            return 1
        parent_dir = parent_dir.parent

    raise ValueError(f"No se pudo determinar la clase para: {file_path}")


def prepare_dataset(
    raw_data_dir: Path,
    processed_data_dir: Path,
    seed: int | None = None,
    testing_ratio: float = 0.2,
) -> Path:
    """
    Función para preparar y cargar los datos en grupos de `train` y `test`. Procesa imágenes médicas en formatos `.tif`, `.czi`, `.nd2`, `.jpg` y los convierte en `.png`. El dataset se arma considerando 2 clases:
    - `0`: Imágenes sin metástasis y controles sanos.
    - `1`: Imágenes con metástasis y controles no sanos.
    """

    if not raw_data_dir.exists():
        raise FileNotFoundError(f"El directorio de datos raw no existe: {raw_data_dir}")

    # 1. Limpiar y crear directorios
    if processed_data_dir.exists():
        shutil.rmtree(processed_data_dir)
    processed_data_dir.mkdir(parents=True, exist_ok=True)

    temp_processed_dir = processed_data_dir / "all_data_temp"
    if temp_processed_dir.exists():
        shutil.rmtree(temp_processed_dir)
    temp_processed_dir.mkdir(parents=True, exist_ok=True)

    # 2. Procesar archivos
    files = [
        f
        for f in raw_data_dir.rglob("*")
        if f.suffix.lower() in [".nd2", ".czi", ".tif", ".tiff", ".jpg"]
    ]
    print(f"- Procesando {len(files)} archivos desde {raw_data_dir}...")
    image_idx = 0
    for file in tqdm(files):
        success, result = convert_to_png(file)
        class_idx = get_class_index(file, raw_data_dir)

        if success:
            output_filename = (
                temp_processed_dir / f"{class_idx}" / f"{image_idx:04d}.png"
            )
            image_idx += 1
            output_filename.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(output_filename), result)
        else:
            raise RuntimeError(f"Error procesando {file}: {result}")

    # 3. Dividir los datos
    n_images = len(list(temp_processed_dir.rglob("*.png")))
    n_testing_images = round(n_images * testing_ratio)
    fixed(
        input=temp_processed_dir,
        output=processed_data_dir,
        seed=seed,
        fixed=n_testing_images,  # Número fijo de imágenes para testing
        oversample=True,  # Para balancear clases si es necesario
    )
    n_training_images = len(list((processed_data_dir / "train").rglob("*.png")))
    n_testing_images = len(list((processed_data_dir / "val").rglob("*.png")))
    print(f"- Imágenes de entrenamiento por clase: {n_training_images // 2}")
    print(f"- Imágenes de testing por clase: {n_testing_images // 2}")
    print(
        f"- Total imágenes procesadas: {n_training_images + n_testing_images} (train: {n_training_images} | test: {n_testing_images})"
    )

    # 4. Limpiar directorio temporal
    shutil.rmtree(temp_processed_dir)
    print(f"- Dataset preparado en: {processed_data_dir}")


def save_features_checkpoint(x, y, checkpoint_dir: Path, file_name="features.npz"):
    """
    Guarda las características en un archivo de checkpoint.
    """
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        checkpoint_dir / file_name,
        x=x,
        y=y,
    )
    print(f"- Checkpoint de features guardado en: {checkpoint_dir / file_name}")


def load_features_checkpoint(file_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """
    Carga las características desde un archivo de checkpoint.
    """
    if not file_path.exists():
        raise FileNotFoundError(f"El checkpoint no existe: {file_path}")

    data = np.load(file_path)
    x = data["x"]
    y = data["y"]
    print(f"- Checkpoint de features cargado desde: {file_path}")
    return x, y
