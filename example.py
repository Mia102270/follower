import argparse

from env.create_env import create_env_base
from env.custom_maps import MAPS_REGISTRY
from utils.eval_utils import run_episode
from follower.training_config import EnvironmentMazes
from follower.inference import FollowerInferenceConfig, FollowerInference
from follower.preprocessing import follower_preprocessor
from follower_cpp.inference import FollowerConfigCPP, FollowerConfigCPPTurnPenalty, FollowerInferenceCPP
from follower_cpp.preprocessing import follower_cpp_preprocessor


def create_custom_env(cfg, base_time_per_step=1.0, turn_time_per_step=2.0):
    env_cfg = EnvironmentMazes(with_animation=cfg.animation)
    env_cfg.grid_config.num_agents = cfg.num_agents
    env_cfg.grid_config.map_name = cfg.map_name
    env_cfg.grid_config.seed = cfg.seed
    env_cfg.grid_config.max_episode_steps = cfg.max_episode_steps
    if getattr(cfg, 'on_target', None):
        env_cfg.grid_config.on_target = cfg.on_target
    if getattr(cfg, 'target_sequences', None):
        # 序列模式下关闭 MultiMapWrapper，避免重置时丢失 target_sequences
        env_cfg.use_maps = False
        # 需要将 DecMAPFConfig 转换为 GridConfig 以支持 target_sequences
        from pogema import GridConfig
        cfg_dict = env_cfg.grid_config.dict()
        # 若提供 map_name，则直接写入地图字符串以获得正确尺寸（X 规范为 # 以兼容 pogema 解析）
        map_str = MAPS_REGISTRY.get(cfg.map_name) if cfg.map_name else None
        if map_str:
            cfg_dict['map'] = map_str.replace('X', '#')
            if 'size' in cfg_dict:
                del cfg_dict['size']
        # 创建新的 GridConfig 对象（因为 DecMAPFConfig 可能不支持 target_sequences）
        env_cfg.grid_config = GridConfig(**cfg_dict)
        # 在创建 GridConfig 后设置 target_sequences
        env_cfg.grid_config.target_sequences = cfg.target_sequences
        env_cfg.grid_config.target_sequence_loop = True
    if cfg.targets_xy:
        # 设置目标位置
        # 注意：pogema 要求同时设置 agents_xy 和 targets_xy 才能使用自定义位置
        # 若用户未显式设置 num_agents，则以目标数量为准,会覆盖env_cfg.grid_config.num_agents
        env_cfg.grid_config.num_agents = len(cfg.targets_xy)
        # 直接提供地图矩阵，关闭 MultiMapWrapper，避免校验顺序问题
        map_str = MAPS_REGISTRY.get(cfg.map_name)
        if map_str:
            # 当提供 map 字段时，GridConfig 可以从地图中自动推断尺寸，不需要设置 size
            # 但 targets_xy 的验证在创建时进行，会使用错误的 size
            # 解决方法：先创建 GridConfig（不设置 targets_xy 和 agents_xy），然后绕过验证直接设置
            from pogema import GridConfig
            
            cfg_dict = env_cfg.grid_config.dict()
            # 删除 size 字段，让 GridConfig 从 map 中自动推断尺寸
            if 'size' in cfg_dict:
                del cfg_dict['size']
            # 设置 map 字符串（GridConfig 期望 map 是字符串格式；X 规范为 # 以兼容 pogema 解析）
            cfg_dict['map'] = map_str.replace('X', '#')
            cfg_dict['num_agents'] = len(cfg.targets_xy)
            # 先不设置 targets_xy 和 agents_xy，创建 GridConfig（此时 size 会被正确推断）
            cfg_dict.pop('targets_xy', None)
            cfg_dict.pop('agents_xy', None)
            env_cfg.grid_config = GridConfig(**cfg_dict)
            
            # 然后绕过验证直接设置 targets_xy 和 agents_xy（此时 size 已经正确）
            # 注意：需要同时设置 agents_xy，否则 grid.py 中的条件判断会失败，导致随机生成
            # 如果没有提供 agents_xy，我们可以使用 targets_xy 的第一个位置作为初始位置
            # 或者生成一些合理的初始位置
            env_cfg.grid_config.targets_xy = cfg.targets_xy
            # 如果没有提供 agents_xy，使用 targets_xy 的对应位置（或根据需求调整）
            # 这里我们暂时使用 targets_xy 本身，实际使用时可能需要根据需求调整
            if not hasattr(cfg, 'agents_xy') or cfg.agents_xy is None:
                # 默认使用 targets_xy 作为初始位置（可以根据实际需求修改）
                env_cfg.grid_config.agents_xy = cfg.targets_xy
            else:
                env_cfg.grid_config.agents_xy = cfg.agents_xy
            env_cfg.use_maps = False
    return create_env_base(env_cfg, base_time_per_step=base_time_per_step, 
                          turn_time_per_step=turn_time_per_step)


def run_follower(env, path_to_weights=None):
    path = path_to_weights or 'model/follower'
    follower_cfg = FollowerInferenceConfig(path_to_weights=path)
    algo = FollowerInference(follower_cfg)

    env = follower_preprocessor(env, follower_cfg)

    return run_episode(env, algo)


def run_follower_cpp(env, path_to_weights=None):
    path = path_to_weights or 'model/follower-lite'
    follower_cfg = FollowerConfigCPP(path_to_weights=path, num_threads=6)
    algo = FollowerInferenceCPP(follower_cfg)

    env = follower_cpp_preprocessor(env, follower_cfg)

    return run_episode(env, algo)


def run_follower_cpp_tp(env, path_to_weights=None, inference_turn_penalty=2.0):
    """带转弯惩罚的 FollowerLite，可用于加载训练后的新模型。inference_turn_penalty 为推理时规划器转弯惩罚。"""
    path = path_to_weights or 'model/follower-lite'
    override = {"preprocessing": {"turn_penalty": float(inference_turn_penalty)}}
    follower_cfg = FollowerConfigCPPTurnPenalty(path_to_weights=path, num_threads=6, override_config=override)
    algo = FollowerInferenceCPP(follower_cfg)

    env = follower_cpp_preprocessor(env, follower_cfg)

    return run_episode(env, algo)


def main():
    parser = argparse.ArgumentParser(description='Follower Inference Script')
    parser.add_argument('--animation', action='store_false', help='Enable animation (default: %(default)s)')
    parser.add_argument('--num_agents', type=int, default=32, help='Number of agents (default: %(default)d)')
    parser.add_argument('--seed', type=int, default=0, help='Random seed (default: %(default)d)')
    parser.add_argument('--map_name', type=str, default='wfi_warehouse', help='Map name (default: %(default)s)')
    parser.add_argument('--max_episode_steps', type=int, default=256,
                        help='Maximum episode steps (default: %(default)d)')
    parser.add_argument('--show_map_names', action='store_true', help='Shows names of all available maps')

    parser.add_argument('--algorithm', type=str, choices=['Follower', 'FollowerLite', 'FollowerLiteTP'], default='Follower',
                        help='Algorithm: Follower, FollowerLite, FollowerLiteTP(转弯惩罚, default: Follower)')
    parser.add_argument('--targets', type=str, default=None,
                        help='固定目标序列，格式如 "4,2;8,2;12,2"')
    parser.add_argument('--target_seq', type=str, default=None,
                        help='目标序列模式，单 agent 示例："1,1;2,2;3,3"')
    parser.add_argument('--target_seq_multi', type=str, default=None,
                        help='多 agent 目标序列，形如 "0,0;5,5|1,1;6,6"，用 | 分隔不同 agent')
    parser.add_argument('--print_targets', action='store_true',
                        help='打印初始化后的目标坐标（去除边框偏移）')
    parser.add_argument('--gen_poisson_seq', action='store_true',
                        help='基于泊松分布自动生成多 agent 序列（以货架邻居为目标）')
    parser.add_argument('--poisson_lambda', type=float, default=4.0,
                        help='泊松到达率，生成每个 agent 的期望目标数量')
    parser.add_argument('--base_time_per_step', type=float, default=0.5,
                        help='直行一步的基础时间/秒（物理模型: 1 cell=1m, 2m/s → 0.5s/步，默认 0.5）')
    parser.add_argument('--turn_time_per_step', type=float, default=4.83,
                        help='转弯一次的额外时间/秒（物理模型: 90° 转弯减速+旋转+加速，相对直行多 4.83s，默认 4.83）')
    parser.add_argument('--path_to_weights', type=str, default=None,
                        help='模型权重路径，用于加载训练后的新模型（如 experiments/train_dir_tp/exp_tp）')
    parser.add_argument('--inference_turn_penalty', type=float, default=1.0,
                        help='FollowerLiteTP 推理时规划器转弯惩罚（默认 1.0；与训练一致或略高以加强少转弯）')

    args = parser.parse_args()

    if args.show_map_names:
        for map_ in MAPS_REGISTRY:
            print(map_)
        return

    # 解析 targets
    if args.targets:
        try:
            parts = [p.strip() for p in args.targets.split(';') if p.strip()]
            targets_xy = []
            for p in parts:
                xy = [int(x) for x in p.split(',')]
                if len(xy) != 2:
                    raise ValueError
                targets_xy.append(tuple(xy))
            args.targets_xy = targets_xy
        except Exception:
            raise ValueError("解析 --targets 失败，格式示例：\"4,2;8,2;12,2\"")
    else:
        args.targets_xy = None

    # 若需要基于泊松分布生成序列（按 map 中货架邻居可通行点）
    if args.gen_poisson_seq:
        if args.target_seq or args.target_seq_multi:
            raise ValueError("gen_poisson_seq 不能与 target_seq / target_seq_multi 同时使用")
        # 从地图注册表读取 map 字符串
        map_str = MAPS_REGISTRY.get(args.map_name)
        if not map_str:
            raise ValueError(f"map_name={args.map_name} 未找到，无法生成序列")
        grid_lines = map_str.strip().splitlines()
        H, W = len(grid_lines), len(grid_lines[0])
        # 与 pogema grid_config 一致：可通行字符为 . @ $ !；障碍/货架支持 # 与 X（如 kiva_long_aisle）
        traversable_chars = {'.', '@', '$', '!'}
        obstacle_chars = {'#', 'X'}
        shelves = []
        drop_points = {}
        moves = [(1, 0), (-1, 0), (0, 1), (0, -1)]
        for x in range(H):
            for y in range(W):
                if grid_lines[x][y] in obstacle_chars:
                    for dx, dy in moves:
                        nx, ny = x + dx, y + dy
                        if 0 <= nx < H and 0 <= ny < W and grid_lines[nx][ny] in traversable_chars:
                            shelves.append((x, y))
                            drop_points[(x, y)] = (nx, ny)
                            break
        if not drop_points:
            raise ValueError("未找到任何可通行的货架邻居，无法生成目标序列")

        # PogemaSequence 要求每个 agent 的首目标互不相同，故先得到去重后的投递点列表
        unique_drop_points = list({tuple(p) for p in drop_points.values()})
        if args.num_agents > len(unique_drop_points):
            raise ValueError(
                f"地图 '{args.map_name}' 上去重后的投递点数为 {len(unique_drop_points)}，"
                f"小于 num_agents={args.num_agents}。请减少 --num_agents 或使用更多投递点的地图。"
            )

        rng = __import__('numpy').random.default_rng(args.seed)
        # 为每个 agent 分配互不相同的首目标
        rng.shuffle(unique_drop_points)
        first_targets = [list(unique_drop_points[i % len(unique_drop_points)]) for i in range(args.num_agents)]

        seqs = []
        for agent_idx in range(args.num_agents):
            k = rng.poisson(lam=args.poisson_lambda)
            if k <= 0:
                k = 1
            seq = [tuple(first_targets[agent_idx])]  # 首目标固定为分配好的
            drop_list = list(drop_points.values())
            for _ in range(k - 1):
                seq.append(tuple(drop_list[rng.integers(len(drop_list))]))
            seqs.append(seq)
        args.target_sequences = seqs
        args.on_target = 'sequence'
        args.use_maps = False

    # 若提供 target_seq_multi，解析为多 agent 序列
    elif args.target_seq_multi:
        if args.target_seq:
            raise ValueError("不可同时使用 --target_seq 与 --target_seq_multi")
        agent_parts = [p.strip() for p in args.target_seq_multi.split('|') if p.strip()]
        seqs = []
        for ap in agent_parts:
            coord_parts = [c.strip() for c in ap.split(';') if c.strip()]
            seq = []
            for c in coord_parts:
                xy = [int(x) for x in c.split(',')]
                if len(xy) != 2:
                    raise ValueError("target_seq_multi 条目需为 x,y")
                seq.append(tuple(xy))
            if not seq:
                raise ValueError("target_seq_multi 中存在空序列")
            seqs.append(seq)
        args.target_sequences = seqs
        args.num_agents = len(seqs)
        args.on_target = 'sequence'
        # 关闭多地图，避免重置时覆盖序列
        args.use_maps = False
    # 若提供 target_seq，启用 sequence 模式（单 agent 简单支持）
    elif args.target_seq:
        parts = [p.strip() for p in args.target_seq.split(';') if p.strip()]
        seq = []
        for p in parts:
            xy = [int(x) for x in p.split(',')]
            if len(xy) != 2:
                raise ValueError("target_seq 条目需为 x,y")
            seq.append(tuple(xy))
        if not seq:
            raise ValueError("target_seq 不能为空")
        args.target_sequences = [seq]
        args.targets_xy = [seq[0]]
        args.num_agents = 1
        args.on_target = 'sequence'
        args.use_maps = False

    env = create_custom_env(args, base_time_per_step=args.base_time_per_step, 
                           turn_time_per_step=args.turn_time_per_step)

    if args.print_targets:
        # 先 reset 拿到 grid，再打印去边框后的目标坐标
        env.reset(seed=env.grid_config.seed)
        print("configured target_sequences:", env.grid_config.target_sequences)
        print("init targets_xy (no border offset):", env.grid.get_targets_xy(ignore_borders=True))

    path = args.path_to_weights
    if args.algorithm == 'FollowerLite':
        print(run_follower_cpp(env, path))
    elif args.algorithm == 'FollowerLiteTP':
        print(run_follower_cpp_tp(env, path, inference_turn_penalty=args.inference_turn_penalty))
    else:  # Default to 'Follower'
        print(run_follower(env, path))


if __name__ == '__main__':
    main()
