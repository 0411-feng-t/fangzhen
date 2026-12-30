"""用 OpenPI 微调检查点在 MuJoCo 中连续评估三色方块抓放。"""
import argparse
from collections import deque
from contextlib import contextmanager
from io import BytesIO
from multiprocessing import Pipe
from multiprocessing.connection import Connection
from pathlib import Path
from queue import SimpleQueue
import subprocess
import time
import xml.etree.ElementTree as ET

import numpy as np

from train_mujoco_openpi import CHECKPOINTS, CONFIG_NAME, OPENPI, PYTHON, REPO_ID

FPS = 20
CHUNK = 10
TRIAL_SECONDS = 12
CLOSE = 0.70
RELEASE = 0.80
COLOR_NAMES = {'red': '红', 'green': '绿', 'yellow': '黄'}


def latest_checkpoint():
    folders = [p for p in (CHECKPOINTS / CONFIG_NAME).glob('*/*')
               if p.name.isdecimal() and (p / '_CHECKPOINT_METADATA').is_file()
               and (p / 'params/_METADATA').is_file()
               and (p / 'assets' / REPO_ID / 'norm_stats.json').is_file()]
    if not folders:
        raise SystemExit('没有找到同时包含模型参数和归一化统计的完整检查点。')
    return max(folders, key=lambda p: (p.parent.name, int(p.name)))


def policy_worker(fd, checkpoint):
    from openpi.policies import policy_config
    from openpi.training import config

    with Connection(fd) as channel:
        policy = policy_config.create_trained_policy(config.get_config(CONFIG_NAME), checkpoint)
        channel.send_bytes(b'ready')
        while True:
            try:
                packet = channel.recv_bytes()
            except EOFError:
                return
            with np.load(BytesIO(packet), allow_pickle=False) as obs:
                actions = policy.infer({
                    'observation/image': obs['external'], 'observation/wrist_image': obs['wrist'],
                    'observation/state': obs['state'], 'prompt': str(obs['prompt'].item())
                })['actions']
            actions = np.asarray(actions, dtype=np.float32)
            if actions.ndim != 2 or actions.shape[1] != 7 or not len(actions) or not np.isfinite(actions).all():
                raise ValueError('检查点返回的动作应为有限的 N×7 数组。')
            channel.send_bytes(actions[:CHUNK].tobytes())


@contextmanager
def policy_channel(checkpoint):
    # Each side uses its own installed Python environment. Only arrays cross the pipe.
    local, remote = Pipe()
    with local, remote:
        proc = subprocess.Popen([str(PYTHON), '-B', '-u', str(Path(__file__).resolve()),
                                 '--worker', str(remote.fileno()), '--checkpoint', str(checkpoint)],
                                cwd=OPENPI, pass_fds=(remote.fileno(),))
        remote.close()
        try:
            if local.recv_bytes() != b'ready':
                raise RuntimeError('OpenPI 推理进程初始化失败')
            yield local
        except (EOFError, BrokenPipeError, ConnectionResetError) as exc:
            raise RuntimeError('OpenPI 推理进程退出，请查看上方终端输出。') from exc
        finally:
            local.close()
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def physics_scene(scene, objects, fingers):
    """Build a temporary dynamic version of the original all-visual workbench."""
    import mujoco as mj

    root = ET.parse(scene).getroot()
    tool = root.find(".//body[@name='tool0']")
    mount = tool.find('include')
    tool.extend(ET.parse(mount.get('file')).getroot())
    tool.remove(mount)
    actuators = root.find('actuator')
    home = root.find(".//key[@name='home']")
    for servo in actuators:
        joint = root.find(f".//joint[@name='{servo.get('joint')}']")
        servo.set('ctrlrange', joint.get('range', '-6.28319 6.28319'))
        servo.set('kv', '6')
    for finger in fingers:
        name = f'pincopen_{finger}'
        geom = root.find(f".//geom[@name='{name}_visual']")
        geom.attrib.update(contype='8', conaffinity='6', friction='1.2 .01 .001')
        ET.SubElement(actuators, 'position', name=name, joint=name + '_joint', kp='4', kv='.08',
                      forcelimited='true', forcerange='-1 1')
    home.set('ctrl', home.get('ctrl') + ' 0 0 0 0')

    tray = root.find(".//body[@name='demo_bin']")
    table = root.find(".//geom[@name='black_table_top']")
    for geom in [table, *tray.findall('geom')]:
        geom.attrib.update(contype='2', conaffinity='12')
    for obj in objects:
        body = root.find(f".//body[@name='{obj.body}']")
        del body.attrib['mocap']
        ET.SubElement(body, 'freejoint', name=obj.body + '_free')
        body.find('geom').attrib.update(contype='4', conaffinity='14', density='600',
                                        friction='1 .01 .001')
        home.set('qpos', home.get('qpos') + ' ' + body.get('pos') + ' 1 0 0 0')
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))


class Workbench:
    def __init__(self, model, objects, robot):
        import mujoco as mj

        self.m = model
        self.d = mj.MjData(model)
        self.preview = mj.MjData(model)
        self.objects = objects
        self.arm = [model.joint(n).qposadr[0] for n in robot.joints]
        self.servos = [model.actuator(n + '_position').id for n in robot.joints]
        self.finger = [model.joint(f'pincopen_{n}_joint').qposadr[0] for n in robot.fingers]
        self.grip = [model.actuator(f'pincopen_{n}').id for n in robot.fingers]
        self.finger_geoms = {model.geom(f'pincopen_{n}_visual').id for n in robot.fingers}
        self.cubes = [model.geom(o.body + '_visual').id for o in objects]
        self.tray = model.geom('demo_bin_bottom').id
        self.tool = model.body('tool0').id
        self.offset = robot.grip_offset
        # Invert the common gripper calibration used by capture_mujoco.py.
        from capture_mujoco import GRASP_OPEN_FRACTION
        self.angle_scale = robot.grip_angle / (1 - GRASP_OPEN_FRACTION)
        mj.mj_resetDataKeyframe(model, self.d, model.key('home').id)
        mj.mj_forward(model, self.d)

    def tip(self, data):
        return data.xpos[self.tool] + data.xmat[self.tool].reshape(3, 3) @ self.offset

    def state(self):
        opening = 1 - np.abs(self.d.qpos[self.finger]).mean() / self.angle_scale
        return np.r_[self.d.qpos[self.arm], np.clip(opening, 0, 1)].astype(np.float32)

    def nearest(self, tip):
        distances = np.linalg.norm(self.d.geom_xpos[self.cubes] - tip, axis=1)
        index = int(np.argmin(distances))
        return self.objects[index].color, distances[index]

    def preview_chunk(self, actions, stamp, previous):
        import mujoco as mj

        limits = self.m.actuator_ctrlrange[self.servos]
        self.preview.qpos[:] = self.d.qpos
        closing = None
        for i, action in enumerate(actions, 1):
            self.preview.qpos[self.arm] = np.clip(action[:6], *limits.T)
            mj.mj_kinematics(self.m, self.preview)
            color, distance = self.nearest(self.tip(self.preview))
            if closing is None and previous > CLOSE >= action[6]:
                closing = (stamp + i / FPS, color, distance)
            previous = action[6]
        return color, distance, closing

    def step(self, action, cube):
        import mujoco as mj

        limits = self.m.actuator_ctrlrange[self.servos]
        self.d.ctrl[self.servos] = np.clip(action[:6], *limits.T)
        closure = (1 - np.clip(action[6], 0, 1)) * self.angle_scale
        self.d.ctrl[self.grip] = np.array([-1, 1, 1, -1]) * closure
        touched = False
        for _ in range(round(1 / (FPS * self.m.opt.timestep))):
            mj.mj_step(self.m, self.d)
            for contact in self.d.contact:
                a, b = contact.geom1, contact.geom2
                if (a == cube and b in self.finger_geoms) or (b == cube and a in self.finger_geoms):
                    touched = True
        mj.mj_forward(self.m, self.d)
        return touched

    def resting_in_tray(self, index):
        cube = self.cubes[index]
        size = self.m.geom_size[cube]
        extent = np.abs(self.d.geom_xmat[cube].reshape(3, 3)) @ size
        relative = self.d.geom_xpos[cube] - self.d.geom_xpos[self.tray]
        # Tray walls are 8 mm thick. Require the whole block to be inside.
        inside = np.all(np.abs(relative[:2]) + extent[:2] <= self.m.geom_size[self.tray, :2] - .008)
        supported = abs(relative[2] - extent[2] - self.m.geom_size[self.tray, 2]) < .003
        dof = self.m.joint(self.objects[index].body + '_free').dofadr[0]
        return inside and supported and np.linalg.norm(self.d.qvel[dof:dof + 3]) < .02


def run_trial(bench, index, channel, renderer, options, window, keys):
    from show_workbench import render_pair
    import mujoco as mj

    obj = bench.objects[index]
    cube = bench.cubes[index]
    start_z = bench.d.geom_xpos[cube, 2]
    start_time = bench.d.time
    lifted = paused = pending = False
    stable = 0
    peak = 0.
    actions = deque()
    previous = bench.state()[6]
    status = 'Observing'
    closing_hint = ''
    print(f'评估{COLOR_NAMES[obj.color]}色方块，指令 {obj.task}', flush=True)
    for frame in range(FPS * TRIAL_SECONDS):
        while window.is_running():
            while not keys.empty():
                if keys.get_nowait() == ord('K'):
                    paused = not paused
            if not paused and not actions and not pending:
                external, wrist = render_pair(renderer, bench.d, options)
                packet = BytesIO()
                np.savez(packet, external=external, wrist=wrist, state=bench.state(), prompt=obj.task)
                channel.send_bytes(packet.getvalue())
                pending = True
                status = 'Waiting for policy'
                closing_hint = ''
            if pending and channel.poll():
                batch = np.frombuffer(channel.recv_bytes(), dtype=np.float32).reshape(-1, 7)
                actions.extend(batch)
                pending = False
                color, dist, close = bench.preview_chunk(batch, frame / FPS, previous)
                status = f'Chunk end nearest: {color} ({dist * 100:.1f} cm)'
                closing_hint = 'No close crossing in this chunk'
                if close:
                    stamp, color, dist = close
                    closing_hint = f'Predicted close: {stamp:.2f} s near {color} ({dist * 100:.1f} cm)'
                    print(f'动作预览：预计 {stamp:.2f} 秒闭爪，最近为{COLOR_NAMES[color]}块，距离 {dist*100:.1f} 厘米',
                          flush=True)
            window.set_texts([(mj.mjtFontScale.mjFONTSCALE_100, mj.mjtGridPos.mjGRID_TOPLEFT,
                               f'Target: {obj.color}   {frame/FPS:.2f} s   K: pause/resume',
                               'Paused' if paused else status + '\n' + closing_hint)])
            window.sync()
            if actions and not paused:
                break
            time.sleep(.02)
        else:
            return None

        action = actions.popleft()
        with window.lock():
            touched = bench.step(action, cube)
        stamp = bench.d.time - start_time
        if previous > CLOSE >= action[6]:
            color, dist = bench.nearest(bench.tip(bench.d))
            print(f'闭爪指令 {stamp:.2f} 秒，实际夹爪最近为{COLOR_NAMES[color]}块，距离 {dist*100:.1f} 厘米', flush=True)
        previous = action[6]
        height = bench.d.geom_xpos[cube, 2] - start_z
        peak = max(peak, height)
        lifted |= touched and height >= .05
        placed = lifted and bench.state()[6] >= RELEASE and not touched and bench.resting_in_tray(index)
        stable = stable + 1 if placed else 0
        window.sync()
        time.sleep(1 / FPS)
    success = stable >= FPS // 2
    print(f'{COLOR_NAMES[obj.color]}块：{"成功" if success else "未完成"}，'
          f'最高抬升 {peak*100:.1f} 厘米', flush=True)
    return success


def evaluate(checkpoint):
    import mujoco as mj
    from mujoco import viewer
    from capture_mujoco import HEIGHT, WIDTH
    from show_workbench import CAMERA, SCENE
    from workbench_demo import OBJECTS, ObjectPickPlace

    print(f'读取检查点 {checkpoint}\n正在加载策略，首次推理需要编译。', flush=True)
    model = physics_scene(SCENE, OBJECTS, ObjectPickPlace.fingers)
    bench = Workbench(model, OBJECTS, ObjectPickPlace)
    options = mj.MjvOption()
    options.geomgroup[1] = 0
    keys = SimpleQueue()
    with policy_channel(checkpoint) as channel, mj.Renderer(model, height=HEIGHT, width=WIDTH) as renderer, \
            viewer.launch_passive(model, bench.d, key_callback=keys.put,
                                  show_left_ui=False, show_right_ui=False) as window:
        with window.lock():
            window.cam.lookat[:] = CAMERA['lookat']
            for name in ('distance', 'azimuth', 'elevation'):
                setattr(window.cam, name, CAMERA[name])
            window.opt.geomgroup[1] = 0
        results = []
        for i in range(len(OBJECTS)):
            success = run_trial(bench, i, channel, renderer, options, window, keys)
            if success is None:
                print('窗口已关闭，本轮评估中止。', flush=True)
                return
            results.append(success)
        print(f'本轮成功 {sum(results)}/{len(results)}，每种颜色各一次。', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, help='指定训练步目录，默认使用最新完整检查点')
    parser.add_argument('--worker', type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve() if args.checkpoint else latest_checkpoint()
    if args.worker is None:
        evaluate(checkpoint)
    else:
        policy_worker(args.worker, checkpoint)
