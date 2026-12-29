"""
Adaptive lane-wise signal timing calculator.
Run: python3 signal_time.py
Optional: python3 signal_time.py --counts output_images/vehicle_counts.json
"""
from pathlib import Path
import argparse
import json
from datetime import datetime

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "output_images"

def load_lane_counts(path=None):
    # Map the available detection results to four approach lanes.
    if path and Path(path).exists():
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        totals = [entry.get("total", 0) for entry in raw.values()]
        if totals:
            while len(totals) < 4:
                totals.append(0)
            return {f"Lane_{i+1}": int(totals[i]) for i in range(4)}
    # Explicit demo input used only when no detection count file is supplied.
    return {"Lane_1": 1, "Lane_2": 7, "Lane_3": 7, "Lane_4": 3}

def calculate_timings(lane_counts, min_green=10, max_green=45, yellow=5, cycle=40):
    total = max(1, sum(lane_counts.values()))
    timings = {}
    for lane, count in lane_counts.items():
        green = max(min_green, min(max_green, round((count / total) * cycle)))
        timings[lane] = {
            "Vehicle_Count": count,
            "Total_Weight": count,
            "Green_Time_Seconds": green,
            "Yellow_Time_Seconds": yellow,
            "Red_Time_Seconds": max(0, cycle - green - yellow)
        }
    return timings

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--counts", help="vehicle_counts.json produced by vehicle_detection.py")
    args = parser.parse_args()
    OUTPUT_DIR.mkdir(exist_ok=True)
    lane_counts = load_lane_counts(args.counts)
    timings = calculate_timings(lane_counts)
    packet = {
        "junction_id": "TM_JNC_01",
        "cycle_id": int(datetime.now().timestamp()),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "active_lane": max(lane_counts, key=lane_counts.get),
        "lane_timings": timings
    }
    out = OUTPUT_DIR / "intersection_signal_timings.json"
    out.write_text(json.dumps(packet, indent=4), encoding="utf-8")
    print("LANE DENSITY-BASED SIGNAL TIME ALLOCATION")
    for lane, data in timings.items():
        print(f"\n{lane}:")
        print(f"  Total Weight: {data['Total_Weight']}")
        print(f"  Red Time: {data['Red_Time_Seconds']} seconds")
        print(f"  Yellow Time: {data['Yellow_Time_Seconds']} seconds")
        print(f"  Green Time: {data['Green_Time_Seconds']} seconds")
    print(f"\nJSON timing data saved to: {out}")

if __name__ == "__main__":
    main()
