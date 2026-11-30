#!/usr/bin/env python3
"""Render alternate cameras from captured live MuJoCo qpos; never run IK or physics."""
import argparse
import bisect
import json
import os
from pathlib import Path
import re

os.environ.setdefault("MUJOCO_GL", "glfw")
import cv2
import mujoco
import numpy as np
from PIL import Image

parser = argparse.ArgumentParser()
parser.add_argument("--states", type=Path, required=True)
parser.add_argument("--status", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--scene", type=Path)
parser.add_argument("--fps", type=int, default=20)
parser.add_argument("--width", type=int, default=960)
parser.add_argument("--height", type=int, default=720)
args = parser.parse_args()
scene = args.scene or Path(__file__).resolve().parents[2] / "gensong_wheel_v3/gensong_wheel_v3_scene.xml"
samples = np.loadtxt(args.states, delimiter=",", skiprows=1)
events = [json.loads(line) for line in args.status.read_text().splitlines() if line.strip()]
events.sort(key=lambda event: event["wall_time"])
if not events or len(samples) < 2:
    raise RuntimeError("No usable live state/status recording")
event_times = [event["wall_time"] for event in events]
active = [event for event in events if "state=IDLE " not in event["status"]]
start = max(samples[0, 0], (active[0] if active else events[0])["wall_time"] - 2.0)
faults = [event for event in events if "state=FAULT " in event["status"]]
returns = [event for event in events if "state=EXECUTING_RETURN " in event["status"]]
replay_completions = [event for event in events if "state=IK_REPLAY_COMPLETE " in event["status"]]
legacy_completions = [event for event in events if returns and event["wall_time"] > returns[0]["wall_time"]
                      and "state=IDLE " in event["status"]]
completion = replay_completions or legacy_completions
terminal = faults[0] if faults else completion[0] if completion else events[-1]
end = min(samples[-1, 0], terminal["wall_time"] + 2.0)
args.out.mkdir(parents=True, exist_ok=True)
model = mujoco.MjModel.from_xml_path(str(scene))
if samples.shape[1] != model.nq + 3:
    raise RuntimeError(f"Model nq={model.nq}, captured qpos={samples.shape[1]-3}; refusing mismatched replay")
model.vis.global_.offwidth = args.width
model.vis.global_.offheight = args.height
data = mujoco.MjData(model)
renderer = mujoco.Renderer(model, height=args.height, width=args.width)
base_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
stage_camera = mujoco.MjvCamera()
stage_camera.type = mujoco.mjtCamera.mjCAMERA_FREE
stage_camera.azimuth, stage_camera.elevation, stage_camera.distance = 145, -22, 2.9
views = [("front", 150, -24, 4.35), ("side", 90, -18, 4.35),
         ("rear_oblique", 25, -24, 4.45), ("top", 90, -78, 4.20)]
cameras = []
for name, azimuth, elevation, distance in views:
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = [0.55, -1.55, 0.72]
    camera.azimuth, camera.elevation, camera.distance = azimuth, elevation, distance
    cameras.append(camera)

phase_gifs = {
    "ROBOT_PREPARATION": "00_robot_preparation.gif",
    "BASE_APPROACH": "01_base_approach.gif",
    "CLEARANCE_RAISE": "02_clearance_raise.gif",
    "PLATE_ALIGNMENT": "03_plate_alignment.gif",
    "MOVE_OVER_BOX": "04_move_over_box.gif",
    "VERTICAL_INSERTION": "05_vertical_insertion.gif",
    "TOP_DOWN_INSERT": "05_vertical_insertion.gif",
    "OUTER_CLAMP": "06_outer_clamp.gif",
    "VERTICAL_LIFT": "07_vertical_lift.gif",
    "BASE_TRANSFER": "08_base_transfer.gif",
    "PLACE_AND_RELEASE": "09_place_and_release.gif",
    "RETURN_TO_INITIAL": "10_return_to_initial.gif",
}


def phase_for(event, status):
    phase = event.get("transport_phase")
    if phase in phase_gifs:
        return phase
    match = re.search(r"\btransport_phase=([A-Z_]+)", status)
    if match and match.group(1) in phase_gifs:
        return match.group(1)
    state_match = re.search(r"\bstate=([A-Z_]+)", status)
    state = state_match.group(1) if state_match else "UNKNOWN"
    return {"APPROACHING_BOX": "BASE_APPROACH", "APPROACHING_PLACE": "BASE_TRANSFER",
            "EXECUTING_PLACE": "PLACE_AND_RELEASE", "EXECUTING_RETURN": "RETURN_TO_INITIAL",
            "PREPARING_TORSO_UPRIGHT": "ROBOT_PREPARATION", "MOVING_TO_ZERO": "ROBOT_PREPARATION"}.get(state)


class GifRecorder:
    def __init__(self, path, width, height, fps):
        self.path = path
        self.width = width
        self.height = height
        self.fps = fps
        self.frames = []

    def append(self, rgb):
        frame = cv2.resize(rgb, (self.width, self.height), interpolation=cv2.INTER_AREA)
        indexed = Image.fromarray(frame).quantize(colors=192, method=Image.Quantize.FASTOCTREE)
        self.frames.append(indexed)

    def close(self):
        if self.frames:
            self.frames[0].save(
                self.path,
                save_all=True,
                append_images=self.frames[1:],
                duration=max(20, round(1000 / self.fps)),
                loop=0,
                optimize=True,
                disposal=2,
            )
            self.frames.clear()
        return len(self.frames)

def encoder(path, width, height):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"OpenCV could not open MP4 encoder for {path}")
    return writer

encoders = [encoder(args.out / (name + ".mp4"), args.width, args.height) for name, *_ in views]
mosaic_tile_width = min(args.width, 640)
mosaic_tile_height = min(args.height, 480)
mosaic_encoder = encoder(args.out / "review_4views.mp4", 2 * mosaic_tile_width,
                         2 * mosaic_tile_height)
full_gif_recorder = GifRecorder(args.out / "full_transport.gif", 480, 360, fps=2)
font_scale = max(0.35, 0.55 * args.height / 720.0)
top_bar_height = round(85 * args.height / 720.0)
title_y = round(25 * args.height / 720.0)
status_y = round(51 * args.height / 720.0)
feedback_y = round(75 * args.height / 720.0)
footer_top = round(685 * args.height / 720.0)
footer_y = round(708 * args.height / 720.0)
saved = set()
frame_times = np.arange(start, end, 1.0 / args.fps)
active_gif_phase = None
active_gif_recorder = None
try:
    for frame_index, timestamp in enumerate(frame_times):
        index = np.searchsorted(samples[:, 0], timestamp)
        index = min(len(samples) - 1, index)
        if index > 0 and abs(samples[index-1, 0] - timestamp) < abs(samples[index, 0] - timestamp):
            index -= 1
        event = events[max(0, bisect.bisect_right(event_times, timestamp) - 1)]
        status = event["status"]
        state_match = re.search(r"\bstate=([A-Z_]+)", status)
        state = state_match.group(1) if state_match else "UNKNOWN"
        phase = phase_for(event, status)
        waypoint_match = re.search(r"waypoint_index=(\d+) waypoint_count=(\d+)", status)
        waypoint = "/".join(waypoint_match.groups()) if waypoint_match else "-"
        replay_match = re.search(r"replay_progress_sec=([0-9.eE+-]+)", status)
        progress = f"replay {float(replay_match.group(1)):.1f}s" if replay_match else f"waypoint {waypoint}"
        data.qpos[:] = samples[index, 3:]
        data.time = samples[index, 2]
        mujoco.mj_forward(model, data)
        images = []
        for (name, *_), camera, process in zip(views, cameras, encoders):
            renderer.update_scene(data, camera=camera)
            rgb = renderer.render().copy()
            cv2.rectangle(rgb, (0, 0), (args.width, top_bar_height), (15, 19, 26), -1)
            cv2.putText(rgb, f"ACTUAL LIVE SIMULATION STATE | {phase or state} | {name} | {timestamp-start:.1f}s | 1x",
                        (14, title_y), cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                        (240, 240, 240), 1, cv2.LINE_AA)
            cv2.putText(rgb, f"{state}  {progress}", (14, status_y), cv2.FONT_HERSHEY_SIMPLEX,
                        font_scale,
                        (255, 100, 100) if state == "FAULT" else (100, 230, 190), 1, cv2.LINE_AA)
            clearance = event.get("clearance")
            clearance_text = f"{clearance*1000:.1f} mm" if isinstance(clearance, (int, float)) else "unknown"
            feedback = f"table clearance {clearance_text} | suction {event.get('suction')} | table {event.get('table')} | neighbor {event.get('neighbor')}"
            cv2.putText(rgb, feedback, (14, feedback_y), cv2.FONT_HERSHEY_SIMPLEX,
                        max(0.30, 0.46 * args.height / 720.0),
                        (225, 225, 225), 1, cv2.LINE_AA)
            cv2.rectangle(rgb, (0, footer_top), (args.width, args.height), (15, 19, 26), -1)
            cv2.putText(rgb, "Recorded live MuJoCo qpos; nearest actual frame, no synthetic motion.",
                        (10, footer_y), cv2.FONT_HERSHEY_SIMPLEX,
                        max(0.28, 0.42 * args.height / 720.0),
                        (235, 235, 235), 1, cv2.LINE_AA)
            process.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            images.append(cv2.resize(rgb, (mosaic_tile_width, mosaic_tile_height)))
            if name == "front":
                if frame_index % max(1, args.fps // 2) == 0:
                    full_gif_recorder.append(rgb)
            if name == "front" and phase in phase_gifs:
                if active_gif_phase != phase:
                    if active_gif_recorder is not None:
                        active_gif_recorder.close()
                    active_gif_phase = phase
                    active_gif_recorder = GifRecorder(
                        args.out / phase_gifs[phase], 640, 480, fps=min(10, args.fps))
                selected_body = event.get("selected_body", "")
                selected_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, selected_body)
                if selected_id < 0:
                    selected_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "transport_box_body")
                base_pos = data.xpos[base_body_id]
                box_pos = data.xpos[selected_id]
                stage_camera.lookat[:] = 0.5 * (base_pos + box_pos)
                stage_camera.lookat[2] = max(0.7, 0.5 * (base_pos[2] + box_pos[2]) + 0.35)
                renderer.update_scene(data, camera=stage_camera)
                stage_rgb = renderer.render().copy()
                cv2.rectangle(stage_rgb, (0, 0), (args.width, top_bar_height), (15, 19, 26), -1)
                cv2.putText(stage_rgb, f"ACTUAL LIVE SIMULATION | {phase} | {timestamp-start:.1f}s | 1x",
                            (14, title_y), cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                            (240, 240, 240), 1, cv2.LINE_AA)
                cv2.putText(stage_rgb, f"{state} | suction {event.get('suction')} | table {event.get('table')} | neighbor {event.get('neighbor')}",
                            (14, status_y), cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                            (100, 230, 190), 1, cv2.LINE_AA)
                cv2.rectangle(stage_rgb, (0, footer_top), (args.width, args.height), (15, 19, 26), -1)
                cv2.putText(stage_rgb, "Recorded MuJoCo qpos; actual frames only, no synthetic motion.",
                            (10, footer_y), cv2.FONT_HERSHEY_SIMPLEX,
                            max(0.28, 0.42 * args.height / 720.0),
                            (235, 235, 235), 1, cv2.LINE_AA)
                if frame_index % max(1, args.fps // 10) == 0:
                    active_gif_recorder.append(stage_rgb)
            elif name == "front" and active_gif_recorder is not None:
                active_gif_recorder.close()
                active_gif_phase, active_gif_recorder = None, None
        mosaic = np.concatenate([np.concatenate(images[:2], axis=1), np.concatenate(images[2:], axis=1)], axis=0)
        mosaic_encoder.write(cv2.cvtColor(mosaic, cv2.COLOR_RGB2BGR))
        key = state
        if event.get("suction") is True:
            key = "SUCTION_ATTACHED"
        if key not in saved:
            cv2.imwrite(str(args.out / ("snapshot_" + key.lower() + ".png")), cv2.cvtColor(mosaic, cv2.COLOR_RGB2BGR))
            saved.add(key)
        if frame_index % (args.fps * 10) == 0:
            print(f"Rendering actual recording: {frame_index}/{len(frame_times)} frames", flush=True)
finally:
    renderer.close()
    if active_gif_recorder is not None:
        active_gif_recorder.close()
    full_gif_recorder.close()
    for writer in encoders + [mosaic_encoder]:
        writer.release()
summary = {"source": "actual live MuJoCo qpos captured by the physics loop",
           "model": str(scene), "nq": model.nq, "frames": len(frame_times), "fps": args.fps,
           "duration_sec": end-start, "wall_start": start, "wall_end": end,
           "terminal_status": terminal, "cameras": [view[0] for view in views],
           "phase_gifs": {phase: str(args.out / filename) for phase, filename in phase_gifs.items()
                          if (args.out / filename).exists()},
           "full_transport_gif": str(args.out / "full_transport.gif"),
           "motion_processing": "nearest recorded frame, no interpolation, no IK, no physics stepping"}
(args.out / "review_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2), flush=True)
