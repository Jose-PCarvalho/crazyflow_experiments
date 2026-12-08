import os

os.environ["MUJOCO_GL"] = "egl"
os.environ["SCIPY_ARRAY_API"] = "1"

import subprocess
from pathlib import Path

import numpy as np
import toml

from crazyflow_experiments.figure8 import sim as flight


def main():
    print("Starting video recording...", flush=True)

    # Video settings
    WIDTH = 1920
    HEIGHT = 1080
    FPS = 60

    # Load original configuration
    config = toml.load(Path(__file__).parent / "config.toml")

    duration = config["experiment"]["time"]
    algorithm = config["controller"]["type"]

    config["sim"]["render"] = True
    config["sim"]["fps"] = FPS

    output = Path(f"figure8_{algorithm}_{duration:g}s.mp4")

    print(f"Algorithm: {algorithm}")
    print(f"Trajectory: {duration} seconds")
    print(f"Output: {output.resolve()}")

    # Preserve originals
    OriginalSim = flight.Sim
    original_takeoff = flight.takeoff

    # Disable interactive rendering during takeoff
    def takeoff_no_render(*args, **kwargs):
        kwargs["render"] = False
        return original_takeoff(*args, **kwargs)

    flight.takeoff = takeoff_no_render

    # IMPORTANT:
    # We do NOT disable draw_line anymore.
    # The original sim.py already draws:
    # - the full reference trajectory in green
    # - the future lookahead segment in red
    #
    # So do NOT do this:
    # flight.draw_line = lambda *args, **kwargs: None

    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-loglevel", "warning",
        "-f", "rawvideo",
        "-pixel_format", "rgb24",
        "-video_size", f"{WIDTH}x{HEIGHT}",
        "-framerate", str(FPS),
        "-i", "-",
        "-an",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "18",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(output),
    ]

    video = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)
    frames = 0

    # Replace render() so that every render call writes a frame to the mp4
    class RecordingSim(OriginalSim):
        def render(self, *args, **kwargs):
            nonlocal frames

            frame = super().render(
                mode="rgb_array",
                width=WIDTH,
                height=HEIGHT,
                cam_config={
                    "distance": 5.0,
                    "azimuth": 90.0,
                    "elevation": -10.0,
                    "lookat": np.array([0.0, 0.0, 1.25]),
                },
            )

            frame = np.ascontiguousarray(frame, dtype=np.uint8)

            if frame.shape != (HEIGHT, WIDTH, 3):
                raise RuntimeError(
                    f"Unexpected frame shape: {frame.shape}"
                )

            video.stdin.write(frame.tobytes())
            frames += 1

            if frames % FPS == 0:
                print(f"Recorded {frames / FPS:.1f} seconds", flush=True)

            return frame

    flight.Sim = RecordingSim

    try:
        # Run the original simulation logic unchanged
        flight.main(
            dr_scale=0.0,
            config=config,
        )
    finally:
        video.stdin.close()
        return_code = video.wait()

    if return_code != 0:
        raise RuntimeError(f"FFmpeg exited with code {return_code}")

    if frames == 0:
        raise RuntimeError("No frames were recorded")

    print("\nRecording finished!")
    print(f"Frames: {frames}")
    print(f"Duration: {frames / FPS:.2f} seconds")
    print(f"Saved to: {output.resolve()}")


if __name__ == "__main__":
    main()