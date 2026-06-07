import time

import numpy as np
from pogema import AnimationConfig, AnimationMonitor

from pogema import pogema_v0

from follower.training_config import Environment

import gymnasium
import re
from copy import deepcopy
from pogema import GridConfig

from env.custom_maps import MAPS_REGISTRY
from follower.preprocessing import wrap_preprocessors, PreprocessorConfig


class ProvideGlobalObstacles(gymnasium.Wrapper):
    def get_global_obstacles(self):
        return self.grid.get_obstacles().astype(int).tolist()

    def get_global_agents_xy(self):
        return self.grid.get_agents_xy()


def create_env_base(config: Environment, base_time_per_step=1.0, turn_time_per_step=2.0):
    """
    Create environment with turn tracking and time calculation.
    
    Args:
        config: Environment configuration
        base_time_per_step: Time cost for a straight step (default: 1.0)
        turn_time_per_step: Additional time cost for a turn (default: 2.0)
    """
    env = pogema_v0(grid_config=config.grid_config)
    env = ProvideGlobalObstacles(env)
    if config.use_maps:
        env = MultiMapWrapper(env)
    if config.with_animation:
        env = AnimationMonitor(env, AnimationConfig(directory='renders', egocentric_idx=None))

    # adding turn tracking metrics
    env = TurnTrackingWrapper(env)
    # adding time calculation metrics (depends on TurnTrackingWrapper)
    env = TimeCalculationWrapper(env, base_time_per_step=base_time_per_step, 
                                 turn_time_per_step=turn_time_per_step)
    # adding runtime metrics
    env = RuntimeMetricWrapper(env)

    return env


class TurnTrackingWrapper(gymnasium.Wrapper):
    """
    Wrapper to track turning behavior of agents.
    Tracks the number of turns each agent makes during an episode.
    """
    
    def __init__(self, env):
        super().__init__(env)
        # 动作定义: 0=停止, 1=上, 2=下, 3=左, 4=右
        self._prev_actions = None  # 存储每个agent的上一个动作
        self._turn_counts = None   # 存储每个agent的转弯次数
        self._num_agents = None
    
    @staticmethod
    def _is_turn(prev_action, curr_action):
        """
        判断是否为转弯
        
        Args:
            prev_action: 上一个动作索引 (0=停止, 1=上, 2=下, 3=左, 4=右)
            curr_action: 当前动作索引
            
        Returns:
            bool: True表示转弯，False表示不转弯
        """
        # 如果上一个动作是停止(0)，不算转弯
        if prev_action == 0:
            return False
        # 如果当前动作是停止(0)，不算转弯
        if curr_action == 0:
            return False
        # 如果动作相同，不算转弯
        if prev_action == curr_action:
            return False
        # 其他情况算转弯（方向改变）
        return True
    
    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)
        self._num_agents = self.grid_config.num_agents
        # 初始化：所有agent的上一个动作为None（表示初始状态）
        self._prev_actions = [None] * self._num_agents
        # 初始化转弯计数
        self._turn_counts = [0] * self._num_agents
        return obs
    
    def step(self, actions):
        observations, rewards, terminated, truncated, infos = self.env.step(actions)
        
        # 检测转弯并更新计数
        for agent_idx in range(self._num_agents):
            prev_action = self._prev_actions[agent_idx]
            curr_action = actions[agent_idx]
            
            # 如果这不是第一步（有上一个动作），检测是否转弯
            if prev_action is not None:
                if self._is_turn(prev_action, curr_action):
                    self._turn_counts[agent_idx] += 1
            
            # 更新上一个动作
            self._prev_actions[agent_idx] = curr_action
        
        # 在episode结束时，添加统计数据到metrics
        if all(terminated) or all(truncated):
            if 'metrics' not in infos[0]:
                infos[0]['metrics'] = {}
            
            # 计算统计信息
            total_turns = sum(self._turn_counts)
            avg_turns = total_turns / self._num_agents if self._num_agents > 0 else 0.0
            max_turns = max(self._turn_counts) if self._turn_counts else 0
            min_turns = min(self._turn_counts) if self._turn_counts else 0
            
            # 添加统计数据到metrics
            infos[0]['metrics'].update({
                'total_turns': total_turns,
                'avg_turns_per_agent': avg_turns,
                'max_turns': max_turns,
                'min_turns': min_turns,
                'turn_counts': self._turn_counts.copy()  # 每个agent的转弯次数列表
            })
        
        return observations, rewards, terminated, truncated, infos


class TimeCalculationWrapper(gymnasium.Wrapper):
    """
    Wrapper to calculate execution time considering turn penalties.
    Computes total time based on straight steps and turns.
    """
    
    def __init__(self, env, base_time_per_step=1.0, turn_time_per_step=2.0):
        """
        Initialize time calculation wrapper.
        
        Args:
            env: The environment to wrap
            base_time_per_step: Time cost for a straight step (default: 1.0)
            turn_time_per_step: Additional time cost for a turn (default: 2.0)
                                Total time for a turn = base_time_per_step + turn_time_per_step
        """
        super().__init__(env)
        self.base_time_per_step = base_time_per_step
        self.turn_time_per_step = turn_time_per_step
        self._num_agents = None
        self._step_counts = None  # 每个agent的总步数（非停止动作）
        self._turn_counts = None  # 每个agent的转弯次数（从TurnTrackingWrapper获取）
        self._episode_step = 0
    
    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)
        self._num_agents = self.grid_config.num_agents
        self._step_counts = [0] * self._num_agents
        self._turn_counts = [0] * self._num_agents
        self._episode_step = 0
        return obs
    
    def step(self, actions):
        observations, rewards, terminated, truncated, infos = self.env.step(actions)
        self._episode_step += 1
        
        # 统计每个agent的步数（非停止动作）
        for agent_idx in range(self._num_agents):
            if actions[agent_idx] != 0:  # 0是停止动作
                self._step_counts[agent_idx] += 1
        
        # 在episode结束时，计算时间指标
        if all(terminated) or all(truncated):
            # 尝试从TurnTrackingWrapper获取转弯次数
            # 如果TurnTrackingWrapper已经添加了metrics，我们可以从那里获取
            if 'metrics' in infos[0] and 'turn_counts' in infos[0]['metrics']:
                self._turn_counts = infos[0]['metrics']['turn_counts']
            else:
                # 如果没有，初始化为0（这种情况不应该发生，因为TurnTrackingWrapper在前面）
                self._turn_counts = [0] * self._num_agents
            
            if 'metrics' not in infos[0]:
                infos[0]['metrics'] = {}
            
            # 计算每个agent的时间
            agent_times = []
            agent_path_lengths = []
            for agent_idx in range(self._num_agents):
                straight_steps = self._step_counts[agent_idx] - self._turn_counts[agent_idx]
                turns = self._turn_counts[agent_idx]
                # 总时间 = 直行步数 * 基础时间 + 转弯次数 * (基础时间 + 转弯额外时间)
                # 或者：总时间 = 总步数 * 基础时间 + 转弯次数 * 转弯额外时间
                total_time = (self._step_counts[agent_idx] * self.base_time_per_step + 
                             turns * self.turn_time_per_step)
                agent_times.append(total_time)
                agent_path_lengths.append(self._step_counts[agent_idx])
            
            # 计算总体统计
            total_time = sum(agent_times)
            total_path_length = sum(agent_path_lengths)
            total_turns = sum(self._turn_counts)
            turn_penalty_time = total_turns * self.turn_time_per_step  # 转弯带来的额外耗时（秒）
            avg_time_per_agent = total_time / self._num_agents if self._num_agents > 0 else 0.0
            avg_path_length = total_path_length / self._num_agents if self._num_agents > 0 else 0.0
            max_time = max(agent_times) if agent_times else 0.0
            min_time = min(agent_times) if agent_times else 0.0
            
            # 计算效率指标：路径长度 / 总时间（越大越好，表示单位时间走的距离更远）
            efficiency = total_path_length / total_time if total_time > 0 else 0.0
            
            # 添加时间相关指标到metrics
            infos[0]['metrics'].update({
                'total_execution_time': total_time,
                'turn_penalty_time': turn_penalty_time,
                'avg_execution_time_per_agent': avg_time_per_agent,
                'max_execution_time': max_time,
                'min_execution_time': min_time,
                'total_path_length': total_path_length,
                'avg_path_length': avg_path_length,
                'efficiency': efficiency,  # 路径长度/时间，越大越好
                'agent_execution_times': agent_times,  # 每个agent的执行时间列表
                'agent_path_lengths': agent_path_lengths,  # 每个agent的路径长度列表
            })
        
        return observations, rewards, terminated, truncated, infos


class RuntimeMetricWrapper(gymnasium.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self._start_time = None
        self._env_step_time = None

    def step(self, actions):
        env_step_start = time.monotonic()
        observations, rewards, terminated, truncated, infos = self.env.step(actions)
        env_step_end = time.monotonic()
        self._env_step_time += env_step_end - env_step_start
        if all(terminated) or all(truncated):
            final_time = time.monotonic() - self._start_time - self._env_step_time
            if 'metrics' not in infos[0]:
                infos[0]['metrics'] = {}
            infos[0]['metrics'].update(runtime=final_time)
        return observations, rewards, terminated, truncated, infos

    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)
        self._start_time = time.monotonic()
        self._env_step_time = 0.0
        return obs


class MultiMapWrapper(gymnasium.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self._configs = []
        self._rnd = np.random.default_rng(self.grid_config.seed)
        pattern = self.grid_config.map_name
        # 保存自定义的 targets_xy（如果有）
        custom_targets_xy = getattr(self.grid_config, 'targets_xy', None)

        if pattern:
            for map_name in sorted(MAPS_REGISTRY):
                if re.match(pattern, map_name):
                    cfg = deepcopy(self.grid_config)
                    map_str = MAPS_REGISTRY[map_name]
                    lines = map_str.splitlines()
                    cfg_dict = cfg.dict()
                    cfg_dict['map'] = map_str
                    cfg_dict['map_name'] = map_name
                    # 当提供 map 字段时，GridConfig 可以从地图中自动推断尺寸，不需要设置 size
                    # 如果 size 字段存在，删除它以避免类型错误（GridConfig 期望 size 为整数，不是元组）
                    if 'size' in cfg_dict:
                        del cfg_dict['size']
                    # 如果有自定义 targets_xy，在创建前写入
                    if custom_targets_xy is not None:
                        cfg_dict['targets_xy'] = custom_targets_xy
                    cfg = GridConfig(**cfg_dict)
                    self._configs.append(cfg)
            if not self._configs:
                raise KeyError(f"No map matching: {pattern}")

    def reset(self, seed=None, **kwargs):
        self._rnd = np.random.default_rng(seed)
        if self._configs is not None and len(self._configs) >= 1:
            map_idx = self._rnd.integers(0, len(self._configs))
            cfg = deepcopy(self._configs[map_idx])
            # 保留原有的 targets_xy（如果有）
            if hasattr(self.grid_config, 'targets_xy') and self.grid_config.targets_xy is not None:
                cfg.targets_xy = self.grid_config.targets_xy
            self.env.unwrapped.grid_config = cfg
            self.env.unwrapped.grid_config.seed = seed
        return self.env.reset(seed=seed, **kwargs)


def main():
    env = create_env_base(config=Environment())
    env = wrap_preprocessors(env, config=PreprocessorConfig())
    env.reset()
    env.render()


if __name__ == '__main__':
    main()
