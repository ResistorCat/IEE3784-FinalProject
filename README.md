# Clasificador de Metástasis en Cancer de Mama

## Resumen del Proyecto
Este proyecto implementa un sistema de clasificación automática para la detección de metástasis en muestras de cáncer de mama, específicamente utilizando la Transformada de Hough para identificar estructuras rectilíneas que podrían correlacionarse con la presencia de metástasis.

## Metodología
El flujo de procesamiento consta de las siguientes etapas:

1.  **Preprocesamiento y Extracción de Características**:
    *   **Detección de Bordes**: Se utiliza el algoritmo de Canny.
    *   **Detección de Líneas**: Aplicación de la Transformada de Hough Probabilística para encontrar segmentos rectos.
    *   **Cálculo de Descriptores**: Se extraen características basadas en la orientación y cantidad de líneas detectadas.

2.  **Selección y Reducción de Dimensionalidad**:
    *   **Selección (SFS)**: Sequential Feature Selection para identificar las variables más relevantes.
    *   **PCA**: Análisis de Componentes Principales conservando el 95% de la varianza explicada.

3.  **Clasificación**:
    *   Se utiliza un modelo **SVM (Support Vector Machine)** con kernel **Lineal**, que demostró el mejor desempeño durante la validación.

## Resultados
El modelo seleccionado obtuvo los siguientes resultados en el conjunto de prueba independiente:

*   **Accuracy**: 67.24%
*   **ROC AUC**: 0.73
*   **Precision (Clase Metastásica)**: 0.86
*   **Recall (Clase Metastásica)**: 0.41

El sistema demuestra una alta capacidad para confirmar metástasis cuando detecta patrones rectilíneos (alta precisión), aunque es conservador en su detección (bajo recall).

## Estructura del Código

*   `main.py`: Script principal para ejecutar el entrenamiento y la evaluación de los modelos.
*   `features.py`: Módulo encargado de la extracción de características (Canny, Hough, descriptores).
*   `classifier.py`: Contiene la lógica para el entrenamiento de clasificadores y la evaluación (Cross-Validation, métricas).
*   `data.py`: Funciones para la carga de imágenes y gestión del dataset.
*   `visualization.py`: Herramientas para generar gráficos y visualizaciones (matrices de confusión, PCA, etc.).
*   `generate_report_figures.py`: Script auxiliar para generar alguna de las figuras incluidas en el informe.
*   `post.py`: Utilidades para el post-procesamiento de resultados.
*   `requirements.txt`: Lista de dependencias del proyecto.

## Requisitos

- **Python 3.11** o superior.

## Instrucciones

Para replicar los experimentos se deben seguir los siguientes pasos:

1. (Opcional) Crear un entorno virtual. Para ello, se puede usar virtualenv o venv:

   ```bash
   python -m venv .venv
   source .venv/bin/activate  # En Windows usar `.venv\Scripts\activate`
   ```

2. Instalar las dependencias:

   ```bash
   pip install -r requirements.txt
   ```

3. (Opcional) Descargar los datos para **extraer características**. Se debe copiar el contenido de los archivos comprimidos entregados en el enunciado del proyecto dentro de la carpeta `data/raw/` (debe ser creada si no existe). Por ejemplo:

   ```bash
   data/raw/Controles
   data/raw/Metastásico
   data/raw/No metastaásico
   ```

4. Ejecutar el script `main.py` para entrenar y evaluar los modelos:

   ```bash
   python main.py
   ```

   el script preguntará si se desean ejecutar ciertos pasos del pipeline. Al final se correrán los experimentos de clasificación y se mostrarán los resultados. Las figuras generadas se guardarán en la carpeta `figures/`.
