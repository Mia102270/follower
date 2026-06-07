from sys import argv

from follower.training_config import Experiment
from follower.training_utils import run, create_sf_config


def recursive_update(experiment: dict, key, value):
    """支持嵌套 key，如 preprocessing.turn_penalty（转弯惩罚训练）"""
    if '.' in key:
        parts = key.split('.', 1)
        if parts[0] in experiment and isinstance(experiment[parts[0]], dict):
            return recursive_update(experiment[parts[0]], parts[1], value)
        return False
    if key in experiment:
        experiment[key] = value
        return True
    for k, v in experiment.items():
        if isinstance(v, dict):
            if recursive_update(v, key, value):
                return True
    return False


def update_dict(target_dict, keys, values):
    for key, value in zip(keys, values):
        if recursive_update(target_dict, key, value):
            print(f'Updated {key} to {value}')
        else:
            raise KeyError(f'Could not find {key} in experiment')


def parse_args_to_items(argv_):
    keys = []
    values = []

    for arg in argv_[1:]:
        key, value = arg.split('=')
        key = key.replace('--', '')

        keys.append(key)
        values.append(value)

    return keys, values


def parse_run_id(argv_):
    """从命令行解析 --run_id=数字，仅用于实验命名，不写入 SF config。"""
    for arg in argv_[1:]:
        if arg.startswith('--run_id=') or arg.startswith('run_id='):
            try:
                return int(arg.split('=')[1].strip())
            except (ValueError, IndexError):
                pass
    return None


def main():
    experiment = Experiment()
    experiment = create_sf_config(experiment).__dict__
    keys, values = parse_args_to_items(list(argv))
    # run_id 只用于实验命名，不写入 SF config，避免 update_dict 报 KeyError
    run_id = parse_run_id(list(argv))
    filtered = [(k, v) for k, v in zip(keys, values) if k != 'run_id']
    keys, values = (list(zip(*filtered)) if filtered else ([], []))

    # check all args and replace them in experiment recursively
    update_dict(experiment, keys, values)

    # 实验名由 (turn_penalty, turn_penalty_reward) 唯一决定 → 不同惩罚参数 = 不同目录，不会覆盖
    preproc = experiment.get('preprocessing')
    if preproc is None:
        preproc = {}

    def _get(obj, key, default=0):
        if isinstance(obj, dict):
            return obj.get(key, default)
        return getattr(obj, key, default)

    try:
        tp = float(_get(preproc, 'turn_penalty', 0))
    except (TypeError, ValueError):
        tp = 0
    try:
        rw = float(_get(preproc, 'turn_penalty_reward', 0))
    except (TypeError, ValueError):
        rw = 0

    base = experiment.get('experiment', 'exp')
    if not isinstance(base, str):
        base = str(base)
    # 名字带 tp/rw → 同参数同目录（可 resume/overwrite），不同参数不同目录（不覆盖）
    name = f"{base}_tp{tp}_rw{rw}"
    if run_id is not None:
        name = f"{name}_run{run_id}"
    experiment['experiment'] = name
    print(f"Experiment name (by penalty params, no overwrite): {experiment['experiment']}")

    run(config=experiment)


if __name__ == '__main__':
    main()