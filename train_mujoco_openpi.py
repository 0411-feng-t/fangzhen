"""使用已处理的 MuJoCo 仿真数据启动 OpenPI π₀.₅ LoRA 微调。"""

import argparse
from datetime import datetime
import os
from pathlib import Path
import secrets


ROOT = Path(__file__).resolve().parent
OPENPI = Path('/home/xia/openpi')
PYTHON = OPENPI / '.venv/bin/python'
TRAIN = OPENPI / 'scripts/train.py'
READY = ROOT / 'openpi_ready'
CHECKPOINTS = ROOT / 'openpi_checkpoints'
CONFIG_NAME = 'pi05_ur3_lora'
REPO_ID = Path('local/ur3_task')
DEFAULT_STEPS = 2000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, help='处理结果目录，默认选最近一次处理的数据')
    parser.add_argument('--steps', type=int, default=DEFAULT_STEPS,
                        help=f'微调步数，默认 {DEFAULT_STEPS}')
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('微调步数必须为正整数')

    metadata = Path('lerobot') / REPO_ID / 'meta/info.json'
    norm_stats = Path('assets') / CONFIG_NAME / REPO_ID / 'norm_stats.json'
    package = args.data
    if package is None:
        candidates = [path for path in READY.glob('ur3_front_*')
                      if (path / metadata).is_file() and (path / norm_stats).is_file()]
        package = max(candidates, key=lambda path: (path.stat().st_mtime_ns, path.name), default=None)
    if package is None:
        parser.error(f'{READY} 中没有已处理的数据，请先运行「处理 MuJoCo 数据供 OpenPI 使用」')

    package = package.resolve()
    for required in (metadata, norm_stats):
        if not (package / required).is_file():
            parser.error(f'处理结果缺少 {package / required}')
    if not os.access(PYTHON, os.X_OK) or not TRAIN.is_file():
        parser.error(f'找不到可用的 OpenPI 训练入口 {TRAIN}')

    experiment = f'mujoco_{datetime.now():%Y%m%d_%H%M%S}_{secrets.token_hex(3)}'
    dataset_home = package / 'lerobot'
    assets = package / 'assets'
    env = dict(os.environ, HF_LEROBOT_HOME=str(dataset_home),
               HF_DATASETS_CACHE=str(CHECKPOINTS / '.datasets_cache'),
               HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1', JAX_PLATFORMS='cuda')
    env.setdefault('CUDA_VISIBLE_DEVICES', '0')
    env.setdefault('XLA_PYTHON_CLIENT_MEM_FRACTION', '0.9')

    print(f'训练数据 {dataset_home / REPO_ID}', flush=True)
    print(f'归一化统计 {package / norm_stats}', flush=True)
    print(f'从 π₀.₅ Base 开始 LoRA 微调，共 {args.steps} 步', flush=True)
    print(f'检查点目录 {CHECKPOINTS / CONFIG_NAME / experiment}', flush=True)
    command = [
        str(PYTHON), '-B', '-u', str(TRAIN), CONFIG_NAME,
        '--exp-name', experiment,
        '--assets-base-dir', str(assets),
        '--checkpoint-base-dir', str(CHECKPOINTS),
        '--num-train-steps', str(args.steps),
        '--num-workers', '0',
        '--log-interval', '50',
        '--save-interval', '500',
    ]
    os.chdir(OPENPI)
    os.execve(PYTHON, command, env)


if __name__ == '__main__':
    main()
