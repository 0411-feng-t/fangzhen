"""自动采集当前 UR3 工作台的运动学抓放演示并导出 LeRobot 数据。"""

import argparse
from collections import Counter
from datetime import datetime
import json
import math
import os
from pathlib import Path
import secrets
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np


ROOT = Path(__file__).resolve().parent
OPENPI_PYTHON = Path('/home/xia/openpi/.venv/bin/python')
DEFAULT_EPISODES = 15
FPS = 20
WIDTH, HEIGHT = 640, 480
GRASP_OPEN_FRACTION = .45
CAMERA_FEATURES = ('observation.images.global', 'observation.images.wrist')


def write_report(path, report):
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def capture_episodes(stage, count, seed):
    os.environ.setdefault('MUJOCO_GL', 'egl')
    import mujoco as mj
    from show_workbench import CAMERA_NAMES, SCENE, render_pair
    from workbench_demo import OBJECTS, ObjectPickPlace

    model = mj.MjModel.from_xml_path(str(SCENE))
    data = mj.MjData(model)
    home = model.key('home').id
    options = mj.MjvOption()
    options.geomgroup[1] = 0
    rng = np.random.default_rng(seed)
    report = {
        'source': 'MuJoCo scripted kinematic pick-and-place',
        'object_motion': 'scripted mocap pose',
        'scene': SCENE.name,
        'fps': FPS,
        'width': WIDTH,
        'height': HEIGHT,
        'seed': seed,
        'state_action_names': [*ObjectPickPlace.joints, 'gripper_open_fraction'],
        'cameras': dict(zip(CAMERA_FEATURES, CAMERA_NAMES)),
        'sequence_semantics': 'one episode per color; robot and objects carry over within each three-color round',
        'state_semantics': 'absolute joint radians and simulated opening at observation time',
        'action_semantics': 'next scripted joint and gripper targets 1/20 s after the observation; final target holds',
        'gripper_semantics': 'common calibration: 1.0 open, 0.45 opening fraction at 0.45 rad closure',
        'episodes': [],
    }

    with mj.Renderer(model, height=HEIGHT, width=WIDTH) as renderer:
        for episode in range(count):
            round_index, object_index = divmod(episode, len(OBJECTS))
            if object_index == 0:
                mj.mj_resetDataKeyframe(model, data, home)
                start_pose = None
                round_time = 0.0
                for item in OBJECTS:
                    body = model.body(item.body)
                    position = body.pos.copy()
                    if round_index:
                        position[:2] += rng.uniform([-.012, -.010], [.012, .010])
                    data.mocap_pos[int(body.mocapid[0])] = position

            target = OBJECTS[object_index]
            cube = model.body(target.body)
            nominal = cube.pos.copy()
            cube.pos[:] = data.mocap_pos[int(cube.mocapid[0])]
            try:
                demo = ObjectPickPlace(model, target, start_pose=start_pose, return_home=False)
            finally:
                cube.pos[:] = nominal
            duration = demo.duration
            timestamps = np.arange(math.ceil(duration * FPS) + 1) / FPS
            states = np.empty((len(timestamps), 7), dtype=np.float32)
            frames = np.empty((len(CAMERA_FEATURES), len(timestamps), HEIGHT, WIDTH, 3), dtype=np.uint8)
            peak = float(demo.start[2])
            print(f'采集 {episode + 1}/{count}（{target.color}），{len(timestamps)} 帧/相机', flush=True)
            for index, stamp in enumerate(timestamps):
                elapsed = min(float(stamp), duration)
                data.time = round_time + elapsed
                finished = demo.tick(data, elapsed)
                frames[:, index] = render_pair(renderer, data, options)
                closure = np.abs(data.qpos[demo.finger]).mean() / ObjectPickPlace.grip_angle
                states[index, :6] = data.qpos[demo.arm]
                states[index, 6] = np.clip(1.0 - (1.0 - GRASP_OPEN_FRACTION) * closure, 0.0, 1.0)
                peak = max(peak, float(data.mocap_pos[demo.cube, 2]))

            lift = peak - demo.start[2]
            if not (finished and lift > .10 and np.allclose(data.mocap_pos[demo.cube], demo.end)
                    and np.allclose(data.qpos[demo.arm], demo.end_pose) and np.isfinite(states).all()):
                raise RuntimeError(f'第 {episode + 1} 条脚本演示未完整结束')
            start_pose = demo.end_pose
            round_time += duration
            actions = np.concatenate((states[1:], states[-1:]), axis=0)
            np.savez_compressed(stage / f'episode_{episode:06d}.npz', frames=frames,
                                state=states, action=actions)
            report['episodes'].append({
                'episode_index': episode, 'round_index': round_index,
                'frames': len(timestamps), 'duration_s': duration,
                'object': target.body, 'color': target.color, 'task': target.task,
                'start_xyz_m': demo.start.tolist(), 'target_xyz_m': demo.end.tolist(),
                'peak_lift_m': float(lift), 'scripted_replay_complete': True,
            })
            del frames
    write_report(stage / 'capture_report.json', report)


def export_lerobot(stage):
    from lerobot.common.datasets.lerobot_dataset import CODEBASE_VERSION, LeRobotDataset

    if CODEBASE_VERSION != 'v2.1':
        raise RuntimeError(f'OpenPI 当前需要 LeRobot v2.1，检测到 {CODEBASE_VERSION}')
    report = json.loads((stage / 'capture_report.json').read_text(encoding='utf-8'))
    features = {
        key: {'dtype': 'float32', 'shape': (7,), 'names': report['state_action_names']}
        for key in ('observation.state', 'action')
    }
    features.update({
        key: {'dtype': 'video', 'shape': (HEIGHT, WIDTH, 3), 'names': ['height', 'width', 'channels']}
        for key in CAMERA_FEATURES
    })
    dataset = LeRobotDataset.create(repo_id='local/ur3_sim_front', root=stage / 'dataset', fps=FPS,
                                    robot_type='ur3_cb3_external_gripper', features=features)
    for item in report['episodes']:
        episode = item['episode_index']
        with np.load(stage / f'episode_{episode:06d}.npz', allow_pickle=False) as data:
            images, states, actions = data['frames'], data['state'], data['action']
            for frame in range(item['frames']):
                dataset.add_frame({
                    'observation.state': states[frame], 'action': actions[frame], 'task': item['task'],
                    **{key: images[camera, frame] for camera, key in enumerate(CAMERA_FEATURES)},
                })
            dataset.save_episode()
        print(f'已导出第 {episode + 1} 条演示的状态、动作和双视频', flush=True)
        del images, states, actions

    report['total_episodes'] = len(report['episodes'])
    report['total_frames'] = sum(item['frames'] for item in report['episodes'])
    report['episodes_per_color'] = dict(Counter(item['color'] for item in report['episodes']))
    if dataset.num_episodes != report['total_episodes'] or dataset.num_frames != report['total_frames']:
        raise RuntimeError('LeRobot 数据集的总条数或总帧数不一致')
    write_report(dataset.root / '采集报告.json', report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episodes', type=int, default=DEFAULT_EPISODES,
                        help=f'每次采集的条数，默认 {DEFAULT_EPISODES}（红、绿、黄各 5 条）')
    parser.add_argument('--output', type=Path, default=ROOT / 'sim_datasets', help='数据集存放目录')
    parser.add_argument('--seed', type=int, help='固定方块起点的随机种子')
    parser.add_argument('--export-stage', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.export_stage is not None:
        export_lerobot(args.export_stage)
        return
    if args.episodes < 1 or (args.seed is not None and args.seed < 0):
        parser.error('采集条数必须为正整数，随机种子必须为非负整数')
    if not os.access(OPENPI_PYTHON, os.X_OK):
        parser.error(f'找不到用于 LeRobot 导出的解释器 {OPENPI_PYTHON}')

    seed = args.seed if args.seed is not None else secrets.randbits(32)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    try:
        with TemporaryDirectory(prefix='.capture-', dir=output) as staging:
            stage = Path(staging)
            capture_episodes(stage, args.episodes, seed)
            print('正在编码双相机视频并导出 LeRobot 数据', flush=True)
            subprocess.run([str(OPENPI_PYTHON), '-B', '-u', str(Path(__file__).resolve()),
                            '--export-stage', str(stage)], check=True,
                           env=dict(os.environ, HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1'))
            suffix = stage.name.removeprefix('.capture-')
            name = f'ur3_front_方块抓取_{args.episodes}条_{datetime.now():%Y%m%d_%H%M%S}_{suffix}'
            destination = output / name
            if destination.exists():
                raise FileExistsError(destination)
            (stage / 'dataset').rename(destination)
        print(f'采集完成：{destination}', flush=True)
    except KeyboardInterrupt:
        print('已停止采集，本次数据未发布。', file=sys.stderr)
        raise SystemExit(130) from None


if __name__ == '__main__':
    main()
