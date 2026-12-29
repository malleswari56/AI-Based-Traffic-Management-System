"""Run the complete documentation-output pipeline."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

def run(script, *args, optional=False):
    print(f"\n{'='*12} Running {script} {'='*12}", flush=True)
    result = subprocess.run([sys.executable, str(ROOT / script), *args], cwd=ROOT)
    if result.returncode and not optional:
        raise SystemExit(result.returncode)
    return result.returncode == 0

def main():
    # Vehicle detection is attempted first. If OpenCV/model execution fails,
    # the visual/report generator still runs with clearly documented demo counts.
    detected = run("vehicle_detection.py", optional=True)
    if detected:
        run("signal_time.py", "--counts", str(ROOT / "output_images" / "vehicle_counts.json"))
    else:
        print("\nYOLO detection was not completed. The report generator will use its "
              "built-in demonstration lane counts; install requirements and retry detection.")
        run("signal_time.py")
    run("generate_outputs.py")
    print("\nPipeline complete. Open the output_images folder to view generated results.")

if __name__ == "__main__":
    main()
