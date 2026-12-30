"""Open the UR3 workbench and demonstrate three scripted grasps."""

import argparse
from pathlib import Path
from queue import SimpleQueue
import time

import mujoco as mj
import numpy as np
from mujoco import viewer


SCENE = Path(__file__).with_name('ur3_workbench.xml')
CAMERA = dict(lookat=(0.01, -0.15, -0.16), distance=2.95,
              azimuth=144, elevation=-19)
CAMERA_NAMES = ('external_rgb', 'd455_rgb')
CAMERA_WIDTH = 256
CAMERA_HEIGHT = 192
CAMERA_PERIOD = 1 / 20


def render_pair(renderer, snapshot, options):
    """Read both cameras from the same snapshot without stepping the scene."""
    frames = []
    for name in CAMERA_NAMES:
        renderer.update_scene(snapshot, camera=name, scene_option=options)
        frames.append(renderer.render())
    return frames


def show_pair(window, frames):
    viewport = window.viewport
    if viewport is None:
        return
    margin = 10
    bottom_margin = 27
    width = min(CAMERA_WIDTH, (viewport.width - 3 * margin) // 2,
                (viewport.height - bottom_margin - margin) * 2 // 3)
    height = width * CAMERA_HEIGHT // CAMERA_WIDTH
    if height < 1:
        window.clear_images()
        return
    if width != CAMERA_WIDTH:
        rows = np.arange(height) * CAMERA_HEIGHT // height
        columns = np.arange(width) * CAMERA_WIDTH // width
        frames = [frame[rows[:, None], columns] for frame in frames]

    left = viewport.left + margin
    right = viewport.left + viewport.width - width - margin
    bottom = viewport.bottom + bottom_margin
    window.set_images([(mj.MjrRect(x, bottom, width, height), frame)
                       for x, frame in zip((left, right), frames)])


def show_status(window, timestamp, paused, show_cameras):
    grid = mj.mjtGridPos
    font = mj.mjtFontScale.mjFONTSCALE_100
    labels = []
    if show_cameras:
        labels.extend([
            (font, grid.mjGRID_BOTTOMLEFT, 'External RGB', ''),
            (font, grid.mjGRID_BOTTOMRIGHT, 'Wrist RGB', ''),
        ])
    if paused:
        labels.append((font, grid.mjGRID_TOPRIGHT, f'Paused at {timestamp:.2f} s   K to resume', ''))
    elif show_cameras:
        labels.append((font, grid.mjGRID_TOPRIGHT, f'Camera time {timestamp:.2f} s', ''))
    if labels:
        window.set_texts(labels)
    else:
        window.clear_texts()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--demo', action='store_true', help='打开窗口后依次抓放红、绿、黄三个方块')
    args = parser.parse_args()

    from workbench_demo import WorkbenchDemo

    model = mj.MjModel.from_xml_path(str(SCENE))
    data = mj.MjData(model)
    demo = WorkbenchDemo(model)
    home = model.key('home').id
    mj.mj_resetDataKeyframe(model, data, home)
    mj.mj_forward(model, data)
    camera_keys = {ord(key): model.camera(name).id
                   for key, name in zip(('E', 'C'), CAMERA_NAMES)}
    snapshot = mj.MjData(model)
    sensor_options = mj.MjvOption()
    sensor_options.geomgroup[1] = 0
    keys = SimpleQueue()

    print('P 播放或重播　K 暂停或继续　E 外部相机　C 腕部相机　V 显示或隐藏同步画面', flush=True)
    with mj.Renderer(model, height=CAMERA_HEIGHT, width=CAMERA_WIDTH) as renderer, \
            viewer.launch_passive(model, data, key_callback=keys.put,
                                  show_left_ui=False, show_right_ui=False) as window:
        with window.lock():
            window.cam.lookat[:] = CAMERA['lookat']
            window.cam.distance = CAMERA['distance']
            window.cam.azimuth = CAMERA['azimuth']
            window.cam.elevation = CAMERA['elevation']
            window.opt.geomgroup[1] = 0

        start = time.monotonic() + 0.7 if args.demo else None
        paused = False
        show_cameras = True
        next_pair = time.monotonic()
        while window.is_running():
            now = time.monotonic()
            visibility_changed = False
            playback_changed = False
            with window.lock():
                while not keys.empty():
                    key = keys.get_nowait()
                    if key == ord('P'):
                        mj.mj_resetDataKeyframe(model, data, home)
                        mj.mj_forward(model, data)
                        start = now
                        paused = False
                        playback_changed = True
                    elif key == ord('K') and start is not None:
                        if paused:
                            start = now - data.time
                        paused = not paused
                        playback_changed = True
                    elif key in camera_keys:
                        camera = window.cam
                        camera_id = camera_keys[key]
                        if (camera.type == mj.mjtCamera.mjCAMERA_FIXED
                                and camera.fixedcamid == camera_id):
                            camera.type = mj.mjtCamera.mjCAMERA_FREE
                        else:
                            camera.type = mj.mjtCamera.mjCAMERA_FIXED
                            camera.fixedcamid = camera_id
                    elif key == ord('V'):
                        show_cameras = not show_cameras
                        visibility_changed = True
                        next_pair = now

                if start is not None and not paused and now >= start:
                    data.time = min(now - start, demo.duration)
                    if demo.tick(data, data.time):
                        start = None

                capture = show_cameras and now >= next_pair
                if capture:
                    mj.mj_copyData(snapshot, model, data)
                    next_pair = max(next_pair + CAMERA_PERIOD, now)

            if capture:
                show_pair(window, render_pair(renderer, snapshot, sensor_options))
            elif visibility_changed:
                window.clear_images()
            if capture or visibility_changed or playback_changed:
                show_status(window, data.time, paused, show_cameras)
            window.sync()
            time.sleep(1 / 60)


if __name__ == '__main__':
    main()
