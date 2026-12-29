import cv2
from pathlib import Path
from vehicle_detection import load_model, detect_vehicles

ROOT = Path(__file__).resolve().parent
IMAGE_DIR = ROOT / "test_images"


def analyze_density(count):
    if count <= 5:
        return "LOW", 15
    elif count <= 15:
        return "MEDIUM", 30
    else:
        return "HIGH", 45


def main():

    print("\n========== TRAFFIC ANALYSIS AND SIGNAL RECOMMENDATION ==========")

    if not IMAGE_DIR.exists():
        print("Test images folder not found.")
        return

    extensions = {".jpg", ".jpeg", ".png", ".bmp"}

    images = sorted([
        p for p in IMAGE_DIR.iterdir()
        if p.suffix.lower() in extensions
    ])

    if not images:
        print("No images found.")
        return

    net, output_layers, classes = load_model()

    total_vehicles = 0
    vehicle_totals = {}
    total_signal_time = 0
    processed = 0

    for image_path in images:

        image = cv2.imread(str(image_path))

        if image is None:
            continue

        _, counts = detect_vehicles(
            image, net, output_layers, classes, 0.25
        )

        vehicle_count = sum(counts.values())
        density, green_time = analyze_density(vehicle_count)

        total_vehicles += vehicle_count
        total_signal_time += green_time
        processed += 1

        for vehicle, number in counts.items():
            vehicle_totals[vehicle] = (
                vehicle_totals.get(vehicle, 0) + number
            )

        print("\n-----------------------------------")
        print("Image:", image_path.name)
        print("Vehicle count:", vehicle_count)
        print("Vehicle classification:", counts)
        print("Traffic density:", density)
        print("Recommended green signal:", green_time, "seconds")

    if processed == 0:
        print("No images could be processed.")
        return

    average = total_vehicles / processed
    average_signal = total_signal_time / processed

    print("\n========== FINAL TRAFFIC REPORT ==========")
    print("Images analyzed:", processed)
    print("Total vehicles:", total_vehicles)
    print("Average vehicles per image:", round(average, 2))
    print("Vehicle classification:", vehicle_totals)
    print("Average recommended green time:",
          round(average_signal, 2), "seconds")

    print("\nTraffic analysis completed successfully!")


if __name__ == "__main__":
    main()
