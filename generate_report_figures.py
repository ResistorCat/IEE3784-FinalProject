import matplotlib.pyplot as plt
import skimage as ski
from pathlib import Path
import tifffile as tif
from data import convert_to_png

def visualize_processing(image_path, output_path, title_prefix=""):
    if not image_path.exists():
        print(f"Imagen no encontrada: {image_path}")
        return

    result, img = convert_to_png(image_path)
    if len(img.shape) == 3:
        gray_img = ski.color.rgb2gray(img)
    else:
        gray_img = img

    # Parámetros
    sigma = 2.0
    threshold = 10
    line_length = 80
    line_gap = 10
    seed = 42

    # Canny
    edges = ski.feature.canny(gray_img, sigma=sigma)

    # Hough
    lines = ski.transform.probabilistic_hough_line(
        edges,
        threshold=threshold,
        line_length=line_length,
        line_gap=line_gap,
        rng=seed,
    )

    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    ax = axes.ravel()

    ax[0].imshow(gray_img, cmap='gray')
    ax[0].set_title(f'{title_prefix}\nOriginal')
    ax[0].axis('off')

    ax[1].imshow(edges, cmap='gray')
    ax[1].set_title(f'Canny Edges\n(sigma={sigma})')
    ax[1].axis('off')

    ax[2].imshow(gray_img, cmap='gray')
    for p0, p1 in lines:
        ax[2].plot((p0[0], p1[0]), (p0[1], p1[1]), color='red', linewidth=1.5)
    ax[2].set_title(f'Hough Lines\n(Count: {len(lines)})')
    ax[2].axis('off')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Guardado {output_path}")

if __name__ == "__main__":
    # Paths
    base_dir = Path(__file__).parent
    data_dir = base_dir / "data" / "raw" / "Controles"
    output_dir = base_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Process Class 0 (Non-metastatic)
    img0_path = data_dir / "negativo" / "control negativo.tif"
    visualize_processing(img0_path, output_dir / "method_class0.png", "No Metastásica (Clase 0)")

    # Process Class 1 (Metastatic)
    img1_path = data_dir / "positivo" / "control positivo.tif"
    visualize_processing(img1_path, output_dir / "method_class1.png", "Metastásica (Clase 1)")
