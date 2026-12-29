import cv2
import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent

WEIGHTS = ROOT / "yolov7.weights"
CONFIG = ROOT / "yolov7.cfg"
NAMES = ROOT / "coco.names"

OUTPUT_DIR = ROOT / "output_images" / "yolov7_results"

VEHICLE_CLASSES = {
    "car", "bus", "truck", "motorcycle", "bicycle"
}


def load_model():
    if not WEIGHTS.exists():
        raise FileNotFoundError("yolov7.weights not found")

    if not CONFIG.exists():
        raise FileNotFoundError("yolov7.cfg not found")

    if not NAMES.exists():
        raise FileNotFoundError("coco.names not found")

    with open(NAMES, "r") as f:
        classes = [line.strip() for line in f if line.strip()]

    net = cv2.dnn.readNetFromDarknet(
        str(CONFIG),
        str(WEIGHTS)
    )

    output_layers = net.getUnconnectedOutLayersNames()

    print("YOLOv7 loaded successfully!")
    print("Vehicle classes:", VEHICLE_CLASSES)

    return net, output_layers, classes


def detect_vehicles(image, net, output_layers, classes, confidence):

    height, width = image.shape[:2]

    blob = cv2.dnn.blobFromImage(
        image,
        1 / 255.0,
        (416, 416),
        swapRB=True,
        crop=False
    )

    net.setInput(blob)
    outputs = net.forward(output_layers)

    boxes = []
    confidences = []
    class_ids = []

    for output in outputs:
        for detection in output:

            scores = detection[5:]
            class_id = scores.argmax()

            objectness = float(detection[4])
            class_score = float(scores[class_id])
            score = objectness * class_score

            if score < confidence:
                continue

            if class_id >= len(classes):
                continue

            label = classes[class_id]

            if label not in VEHICLE_CLASSES:
                continue

            center_x = int(detection[0] * width)
            center_y = int(detection[1] * height)

            box_width = int(detection[2] * width)
            box_height = int(detection[3] * height)

            x = int(center_x - box_width / 2)
            y = int(center_y - box_height / 2)

            boxes.append([x, y, box_width, box_height])
            confidences.append(score)
            class_ids.append(class_id)

    indexes = cv2.dnn.NMSBoxes(
        boxes,
        confidences,
        confidence,
        0.4
    )

    counts = {}

    if len(indexes) > 0:

        for i in indexes.flatten():

            x, y, w, h = boxes[i]
            label = classes[class_ids[i]]
            score = confidences[i]

            counts[label] = counts.get(label, 0) + 1

            cv2.rectangle(
                image,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

            cv2.putText(
                image,
                f"{label}: {score:.2f}",
                (x, max(y - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )

    return image, counts


def main():

    parser = argparse.ArgumentParser(
        description="YOLOv7 Vehicle Detection System"
    )

    parser.add_argument(
        "--source",
        default="test_images",
        help="Image, video, folder or webcam index"
    )

    parser.add_argument(
        "--conf",
        type=float,
        default=0.25
    )

    parser.add_argument(
        "--show",
        action="store_true"
    )

    parser.add_argument(
        "--save",
        action="store_true"
    )

    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    net, output_layers, classes = load_model()

    source = args.source

    image_extensions = {".jpg", ".jpeg", ".png", ".bmp"}

    source_path = Path(source)

    results = []

    # IMAGE OR FOLDER DETECTION
    if source_path.is_dir():

        image_paths = [
            p for p in source_path.iterdir()
            if p.suffix.lower() in image_extensions
        ]

        if not image_paths:
            print("No images found in the folder.")
            return

        for image_path in image_paths:

            image = cv2.imread(str(image_path))

            if image is None:
                continue

            annotated, counts = detect_vehicles(
                image, net, output_layers,
                classes, args.conf
            )

            print(
                f"{image_path.name}: "
                f"{sum(counts.values())} vehicles | {counts}"
            )

            results.append([image_path.name, counts])

            if args.save:
                cv2.imwrite(
                    str(OUTPUT_DIR / image_path.name),
                    annotated
                )

            if args.show:
                cv2.imshow("YOLOv7 Vehicle Detection", annotated)

                print("Displaying:", image_path.name)
                cv2.waitKey(0)
                print("Press any key to view the next image...")
                cv2.destroyAllWindows()

    elif source_path.is_file() and source_path.suffix.lower() in image_extensions:

        image = cv2.imread(str(source_path))

        if image is None:
            print("Unable to read image.")
            return

        annotated, counts = detect_vehicles(
            image, net, output_layers,
            classes, args.conf
        )

        print(f"{source_path.name}: {counts}")

        results.append([source_path.name, counts])

        if args.save:
            cv2.imwrite(
                str(OUTPUT_DIR / source_path.name),
                annotated
            )

        if args.show:
            cv2.imshow("YOLOv7 Vehicle Detection", annotated)
            cv2.waitKey(0)

    else:

        # VIDEO OR WEBCAM DETECTION
        video_source = int(source) if source.isdigit() else source

        cap = cv2.VideoCapture(video_source)

        if not cap.isOpened():
            print("Unable to open video or webcam.")
            return

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)

        if fps <= 0:
            fps = 25

        writer = None

        if args.save:
            writer = cv2.VideoWriter(
                str(OUTPUT_DIR / "detected_video.mp4"),
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (width, height)
            )

        frame_number = 0

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            annotated, counts = detect_vehicles(
                frame, net, output_layers,
                classes, args.conf
            )

            frame_number += 1

            if frame_number % 30 == 0:
                print(
                    f"Frame {frame_number}: "
                    f"{sum(counts.values())} vehicles | {counts}"
                )

            if writer is not None:
                writer.write(annotated)

            if args.show:
                cv2.imshow("YOLOv7 Vehicle Detection", annotated)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

        cap.release()

        if writer is not None:
            writer.release()

        print("Video processing completed.")
        print("Total frames processed:", frame_number)

    # SAVE DETECTION COUNTS
    if results:

        with open(
            OUTPUT_DIR / "vehicle_counts.csv",
            "w",
            newline=""
        ) as f:

            writer = csv.writer(f)

            writer.writerow(["Image", "Vehicle Counts"])

            for name, counts in results:
                writer.writerow([name, str(counts)])

    cv2.destroyAllWindows()

    print("\nDetection completed!")
    print("Results saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()