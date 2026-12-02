"""Demo: hover open, drop gently, close gripper, lift cube, report success.
The reusable action and observation API is in grasp_env.py (raw interface,
no policy).  This script only runs the demo-only example controller, exactly
like run_golf.py runs golf's demo-only controller.
"""
import argparse
from contextlib import nullcontext
import os
from pathlib import Path
import time

VIDEO_FPS = 60
VIDEO_DURATION = 4.0


def run(headless=False, lower_torque=25.0, pulse_time=1.2, duration=5.0,
        video_path=None):
    has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    if not headless and video_path is None and not has_display:
        raise RuntimeError("No display available. Use --video FILE.mp4 or --headless.")
    if video_path is not None and os.environ.get("MUJOCO_GL") not in ("egl", "osmesa", "wgl"):
        os.environ["MUJOCO_GL"] = "wgl" if os.name == "nt" else "egl"
    import mujoco
    from grasp_demo_controller import DemoGraspController
    from grasp_env import DEMO_LOWER_START, GraspEnvironment

    env = GraspEnvironment()
    controller = DemoGraspController(lower_torque, pulse_time)
    model, data = env.model, env.data
    print(f"Demo descend: gentle PD to grasp angle for {pulse_time:.2f} s "
          f"starting at {DEMO_LOWER_START:.2f} s; close at "
          f"{controller.close_time:.2f} s; lift at {controller.lift_time:.2f} s")
    viewer_context = nullcontext(None)
    if not headless and video_path is None:
        from mujoco import viewer as mjviewer
        viewer_context = mjviewer.launch_passive(model, data)
    renderer = writer = None
    if video_path is not None:
        try:
            import imageio.v2 as imageio
        except ImportError as exc:
            raise RuntimeError("Video needs imageio and imageio-ffmpeg") from exc
        video_path = Path(video_path).expanduser().resolve()
        video_path.parent.mkdir(parents=True, exist_ok=True)
        renderer = mujoco.Renderer(model, height=480, width=640)
        writer = imageio.get_writer(str(video_path), fps=VIDEO_FPS,
                                    codec="libx264", quality=8)
    try:
        with viewer_context as viewer:
            if viewer is not None:
                with viewer.lock():
                    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                    viewer.cam.fixedcamid = model.camera("overview").id
                viewer.sync()
            next_frame = 0
            last_printed_second = -1
            while data.time < duration and (viewer is None or viewer.is_running()):
                step_start = time.perf_counter()
                observation = env.step(controller.command(env))
                second = int(observation["time_s"])
                if second > last_printed_second:
                    print(f"t={observation['time_s']:.1f}s  "
                          f"pinch_dist={observation['pinch_distance_m']:.3f}m  "
                          f"height={observation['cube_height_m']:.3f}m  "
                          f"touched={observation['cube_touched']}  "
                          f"grasped={observation['grasped']}")
                    last_printed_second = second
                if (writer is not None and data.time <= VIDEO_DURATION
                        and data.time >= next_frame / VIDEO_FPS):
                    renderer.update_scene(data, camera="grasp")
                    writer.append_data(renderer.render())
                    next_frame += 1
                if viewer is not None:
                    viewer.sync()
                    remaining = model.opt.timestep - (time.perf_counter() - step_start)
                    if remaining > 0:
                        time.sleep(remaining)
    finally:
        if writer is not None:
            writer.close()
        if renderer is not None:
            renderer.close()
    if video_path is not None:
        print(f"Demo video: {video_path}")
    result = env.observe()
    x, y, z = result["cube_position_m"]
    print(f"Cube final position: x={x:.3f} m, y={y:.3f} m, z={z:.3f} m")
    print(f"Grasped: {result['grasped']}; lifted: {result['lifted']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--video", type=Path, metavar="FILE.mp4")
    parser.add_argument("--lower-torque", type=float, default=25.0,
                        help="elbow torque limit in N m (gentle sim2real cap)")
    parser.add_argument("--pulse-time", type=float, default=1.2,
                        help="seconds for the gentle descend phase")
    parser.add_argument("--duration", type=float, default=5.0)
    args = parser.parse_args()
    if args.pulse_time <= 0 or args.duration <= 0:
        parser.error("--pulse-time and --duration must be positive")
    run(args.headless, args.lower_torque, args.pulse_time, args.duration,
        args.video)