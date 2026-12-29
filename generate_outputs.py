"""
Creates the documented traffic-control visual outputs from vehicle counts.
Run: python3 generate_outputs.py
The visuals are a reproducible simulation; detection counts come from YOLO when available.
"""
from pathlib import Path
import json
import cv2
import numpy as np
from datetime import datetime

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output_images"
OUT.mkdir(exist_ok=True)
LANES = ["North", "East", "South", "West"]

def read_counts():
    path = OUT / "vehicle_counts.json"
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        vals = [v.get("total", 0) for v in data.values()]
        if vals:
            while len(vals) < 4: vals.append(0)
            return vals[:4]
    return [1, 7, 7, 3]

def timings(counts):
    total = max(sum(counts), 1)
    return [max(10, min(45, round(c / total * 40))) for c in counts]

def signal(img, x, y, state):
    cv2.rectangle(img, (x-13,y-38), (x+13,y+38), (35,35,35), -1)
    colors = {"red":(0,0,255), "yellow":(0,220,255), "green":(0,200,0)}
    for j, name in enumerate(("red","yellow","green")):
        c = colors[name] if name == state else (75,75,75)
        cv2.circle(img, (x, y-23+j*23), 8, c, -1)

def intersection(counts, states, title, path, elapsed=0):
    img = np.full((720, 1100, 3), (55,105,55), np.uint8)
    # Four-way roads and lane markings
    cv2.rectangle(img, (0,285), (1100,435), (65,65,65), -1)
    cv2.rectangle(img, (475,0), (625,720), (65,65,65), -1)
    for x in range(0,1100,45): cv2.line(img,(x,360),(x+22,360),(0,210,255),2)
    for y in range(0,720,45): cv2.line(img,(550,y),(550,y+22),(0,210,255),2)
    # Crosswalks
    for i in range(9):
        xx=460+i*22
        cv2.rectangle(img,(xx,270),(xx+10,285),(235,235,235),-1)
        cv2.rectangle(img,(xx,435),(xx+10,450),(235,235,235),-1)
        yy=270+i*22
        cv2.rectangle(img,(460,yy),(475,yy+10),(235,235,235),-1)
        cv2.rectangle(img,(625,yy),(640,yy+10),(235,235,235),-1)
    positions=[(440,235),(665,235),(665,485),(440,485)]
    for i,(x,y) in enumerate(positions):
        signal(img,x,y,states[i])
        cv2.putText(img,str(counts[i]),(x-8,y-48),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),2)
    # Illustrative vehicle icons based on lane count, capped for legibility.
    for lane,count in enumerate(counts):
        n=min(int(count),8)
        for k in range(n):
            if lane in (1,3):
                x=70+k*43 if lane==1 else 1030-k*43
                y=315 if lane==1 else 390
                cv2.rectangle(img,(x-14,y-8),(x+14,y+8),(0,170,255),-1)
            else:
                x=515 if lane==0 else 585
                y=35+k*27 if lane==0 else 685-k*27
                cv2.rectangle(img,(x-8,y-14),(x+8,y+14),(0,170,255),-1)
    cv2.putText(img,title,(25,35),cv2.FONT_HERSHEY_SIMPLEX,.8,(255,255,255),2)
    cv2.putText(img,f"Time Elapsed: {elapsed}s",(900,35),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),2)
    cv2.imwrite(str(path),img)

def main():
    counts=read_counts()
    greens=timings(counts)
    states=["green" if i==max(range(4),key=lambda j:counts[j]) else "red" for i in range(4)]
    # Fig 6.1: normal signal phase example
    intersection(counts,["yellow","red","red","red"],"Traffic Signal Phase Control Simulation",OUT/"fig_6_1_signal_phase.jpg",14)
    # Fig 6.2: YOLO detection montage (uses actual annotated test-image outputs).
    detected = []
    for idx in range(1, 5):
        candidate = OUT / f"detected_{idx}.jpg"
        if candidate.exists():
            frame = cv2.imread(str(candidate))
            if frame is not None:
                frame = cv2.resize(frame, (480, 270))
                cv2.putText(frame, f"YOLO result {idx}", (12, 28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
                detected.append(frame)
    if detected:
        while len(detected) < 4:
            detected.append(np.zeros_like(detected[0]))
        montage = np.vstack((np.hstack(detected[:2]), np.hstack(detected[2:4])))
        cv2.imwrite(str(OUT/"fig_6_2_yolo_vehicle_detection.jpg"), montage)

    # Fig 6.3: initial conditions
    intersection(counts,states,"Initial Traffic Condition Simulation Output",OUT/"fig_6_3_initial_conditions.jpg",8)
    # Fig 6.7: busy multi-lane condition
    busy=[max(5,c*2) for c in counts]
    busy_states=["green" if i==max(range(4),key=lambda j:busy[j]) else "red" for i in range(4)]
    intersection(busy,busy_states,"Multi-Lane Traffic Optimization Simulation",OUT/"fig_6_7_multi_lane.jpg",68)

    # Emergency-priority demonstration: lane with the highest detected count
    # is used as a deterministic demo request; interactive requests are made
    # with keys 1-4 inside simulation.py.
    emergency_lane = counts.index(max(counts))
    emergency_states = ["red"] * 4
    emergency_states[emergency_lane] = "green"
    intersection(counts, emergency_states,
                 f"Emergency Vehicle Priority - Lane {emergency_lane + 1} GREEN",
                 OUT/"fig_6_8_emergency_priority.jpg", 72)
    emergency_packet = {
        "junction_id": "TM_JNC_01",
        "event": "SIMULATED_EMERGENCY_PRIORITY",
        "emergency_vehicle": "Ambulance (manual demo trigger)",
        "priority_lane": f"Lane_{emergency_lane + 1}",
        "signal_state": "GREEN",
        "green_time_seconds": 20,
        "note": "This is a demonstration event, not automatic ambulance recognition."
    }
    (OUT/"emergency_priority_event.json").write_text(
        json.dumps(emergency_packet, indent=4), encoding="utf-8")
    (OUT/"emergency_priority_log.txt").write_text(
        f"EMERGENCY REQUEST: simulated ambulance detected/requested on Lane {emergency_lane + 1}\\n"
        f"PRIORITY ACTION: Lane {emergency_lane + 1} signal changed to GREEN\\n"
        "PRIORITY DURATION: 20 seconds\\n"
        "STATUS: Demonstration output; interactive simulation uses keyboard keys 1-4.\\n",
        encoding="utf-8")

    # Transition log - each phase follows green -> yellow -> red, then next green.
    log=[]
    for i,lane in enumerate(LANES):
        log.append(f"GREEN TS {i+1} -> RED: 0  YELLOW: 5  GREEN: {greens[i]}")
        log.append(f"YELLOW TS {i+1} -> RED: 0  YELLOW: 0  GREEN: {greens[i]}")
        log.append(f"RED TS {i+1} -> RED: {sum(greens)+15}  YELLOW: 0  GREEN: 0")
    (OUT/"signal_state_transition_log.txt").write_text("\n".join(log)+"\n",encoding="utf-8")

    # Timing packet mirrors the documentation structure.
    total=max(sum(counts),1)
    packet={"junction_id":"TM_JNC_01","cycle_id":int(datetime.now().timestamp()),
            "timestamp":datetime.now().isoformat(timespec="seconds"),
            "active_lane":f"Lane_{counts.index(max(counts))+1}","lane_timings":{}}
    for i,c in enumerate(counts):
        g=greens[i]
        packet["lane_timings"][f"Lane_{i+1}"]={"Vehicle_Count":int(c),"Total_Weight":int(c),
            "Green_Time_Seconds":int(g),"Yellow_Time_Seconds":5,
            "Red_Time_Seconds":max(0,60-g-5)}
    (OUT/"intersection_signal_timings.json").write_text(json.dumps(packet,indent=4),encoding="utf-8")

    # Human-readable lane allocation output.
    lines=["LANE DENSITY-BASED SIGNAL TIME ALLOCATION MODE"]
    for i,c in enumerate(counts):
        g=greens[i]
        lines += [f"\nLane {i+1} Timings:",f"    Total Weight: {c}",
                  f"    Red Time: {max(0,60-g-5)} seconds",
                  "    Yellow Time: 5 seconds",f"    Green Time: {g} seconds"]
    (OUT/"lane_density_signal_allocation.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("Generated documentation-aligned outputs in output_images/:")
    for name in ["fig_6_1_signal_phase.jpg","fig_6_2_yolo_vehicle_detection.jpg",
                 "fig_6_3_initial_conditions.jpg","signal_state_transition_log.txt","intersection_signal_timings.json",
                 "lane_density_signal_allocation.txt","fig_6_7_multi_lane.jpg",
                 "fig_6_8_emergency_priority.jpg","emergency_priority_event.json",
                 "emergency_priority_log.txt"]:
        print(" -",name)

if __name__=="__main__":
    main()
