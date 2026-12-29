import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(script, args=None):

    command = [sys.executable, str(ROOT / script)]

    if args:
        command.extend(args)

    subprocess.run(command, cwd=ROOT)


while True:

    print("\n========== AI-BASED TRAFFIC MANAGEMENT SYSTEM ==========")
    print("1. Traffic Simulation (Pygame)")
    print("2. YOLOv7 Vehicle Detection")
    print("3. Traffic Signal Timing Calculator")
    print("4. Traffic Analysis from Images")
    print("0. Exit")

    choice = input("\nChoose an option: ").strip()

    if choice == "1":

        run("simulation.py")

    elif choice == "2":

        print("\nStarting YOLOv7 Vehicle Detection...")

        run("vehicle_detection.py", [
            "--source", "test_images",
            "--conf", "0.25",
            "--show"
        ])

    elif choice == "3":

        run("signal_time.py")

    elif choice == "4":

        print("\nStarting Traffic Analysis...")

        run("traffic_analysis.py")

    elif choice == "0":

        print("Exiting AI-Based Traffic Management System.")
        break

    else:

        print("Invalid option. Please select 0-4.")
