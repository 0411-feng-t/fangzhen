"""将已采集的 MuJoCo 数据整理为本地 OpenPI 数据和归一化统计。"""

import argparse
from datetime import datetime
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq
from lerobot.common.datasets.lerobot_dataset import LeRobotDatasetMetadata
from openpi import transforms
from openpi.shared import normalize
from openpi.training import config


ROOT = Path(__file__).resolve().parent
CAPTURES = ROOT / 'sim_datasets'
CONFIG_NAME = 'pi05_ur3_lora'


def compute_norm_stats(dataset, horizon):
    state_stats = normalize.RunningStats()
    action_stats = normalize.RunningStats()
    relative_joints = transforms.DeltaActions(transforms.make_bool_mask(6, -1))
    time_offsets = np.arange(horizon)
    for episode in sorted(dataset.episodes):
        table = pq.read_table(dataset.root / dataset.get_data_file_path(episode),
                              columns=['observation.state', 'action'])
        states = np.asarray(table['observation.state'].to_pylist(), dtype=np.float32)
        absolute_actions = np.asarray(table['action'].to_pylist(), dtype=np.float32)
        # OpenPI pads each episode's action horizon with its final action.
        indices = np.minimum(np.arange(len(states))[:, None] + time_offsets, len(states) - 1)
        actions = relative_joints({'state': states, 'actions': absolute_actions[indices]})['actions']
        state_stats.update(states.astype(np.float64))
        action_stats.update(actions.astype(np.float64))
        print(f'第 {episode + 1} 条，{len(states)} 帧', flush=True)
    return {'state': state_stats.get_statistics(), 'actions': action_stats.get_statistics()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, help='LeRobot 采集目录，默认使用最近一次采集')
    parser.add_argument('--output', type=Path, default=ROOT / 'openpi_ready', help='处理结果的存放目录')
    args = parser.parse_args()

    source = args.source
    if source is None:
        candidates = [folder for folder in CAPTURES.glob('ur3_front_*')
                      if (folder / 'meta/info.json').is_file()]
        if not candidates:
            parser.error(f'{CAPTURES} 中还没有采集数据，请先运行「采集 MuJoCo UR3 仿真数据」')
        source = max(candidates, key=lambda folder: (folder.stat().st_mtime_ns, folder.name))
    source = source.resolve()
    if not (source / 'meta/info.json').is_file():
        parser.error(f'找不到 LeRobot 数据集 {source}')
    output = args.output.resolve()
    if output == source or source in output.parents:
        parser.error('处理结果目录必须位于源数据集之外')

    training = config.get_config(CONFIG_NAME)
    repo_id = training.data.repo_id
    asset_id = training.data.assets.asset_id or repo_id
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.prepare-', dir=output) as staging:
        stage = Path(staging)
        dataset_root = stage / 'lerobot' / repo_id
        print(f'整理采集数据 {source}', flush=True)
        shutil.copytree(source, dataset_root)
        dataset = LeRobotDatasetMetadata(repo_id, root=dataset_root)
        stats = compute_norm_stats(dataset, training.model.action_horizon)
        normalize.save(stage / 'assets' / CONFIG_NAME / asset_id, stats)

        suffix = stage.name.removeprefix('.prepare-')
        destination = output / f'{source.name}_{datetime.now():%Y%m%d_%H%M%S}_{suffix}'
        stage.rename(destination)

    print(f'处理完成，结果保存在 {destination}', flush=True)
    print(f'HF_LEROBOT_HOME={destination / "lerobot"}', flush=True)
    print(f'OpenPI assets-base-dir={destination / "assets"}', flush=True)


if __name__ == '__main__':
    main()
