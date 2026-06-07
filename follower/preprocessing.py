import numpy as np
import gymnasium
from gymnasium import ObservationWrapper
from gymnasium.spaces import Box, Dict

from follower.planning import ResettablePlanner, PlannerConfig


class PreprocessorConfig(PlannerConfig):
    network_input_radius: int = 5
    intrinsic_target_reward: float = 0.01
    turn_penalty_reward: float = 0.0  # 训练时转弯惩罚（负奖励），让模型学习避免转弯


def follower_preprocessor(env, algo_config):
    env = wrap_preprocessors(env, algo_config.training_config.preprocessing)
    return env


def wrap_preprocessors(env, config: PreprocessorConfig, auto_reset=False):
    env = FollowerWrapper(env=env, config=config)
    env = CutObservationWrapper(env, target_observation_radius=config.network_input_radius)
    env = ConcatPositionalFeatures(env)
    if auto_reset:
        env = AutoResetWrapper(env)
    return env


class FollowerWrapper(ObservationWrapper):

    def __init__(self, env, config: PreprocessorConfig):
        super().__init__(env)
        self._cfg: PreprocessorConfig = config
        self.re_plan = ResettablePlanner(self._cfg)
        self.prev_goals = None
        self.intrinsic_reward = None
        self._prev_actions = None  # 跟踪上一个动作，用于检测转弯（训练时 reward 惩罚）

    @staticmethod
    def get_relative_xy(x, y, tx, ty, obs_radius):
        dx, dy = x - tx, y - ty
        if dx > obs_radius or dx < -obs_radius or dy > obs_radius or dy < -obs_radius:
            return None, None
        return obs_radius - dx, obs_radius - dy

    def observation(self, observations):
        # Update cost penalties based on the current observations, independently for each agent.
        self.re_plan.update(observations)

        # Retrieve the shortest path to the global target for each agent.
        paths = self.re_plan.get_path()

        new_goals = []  # Initialize a list to store new goals for each agent.
        intrinsic_rewards = []  # Initialize a list to store intrinsic rewards for each agent.

        # Iterate through agents and their respective paths.
        for k, path in enumerate(paths):
            obs = observations[k]

            # Check if there is no valid path available or path too short (e.g. already at goal).
            if path is None or len(path) < 2:
                new_goals.append(obs['target_xy'])  # Use the target position as a new goal.
                if path is None:
                    path = []
                else:
                    path = list(path)  # keep path for obstacle drawing below
                intrinsic_rewards.append(0.0)
            else:
                # Check if the agent reached their subgoal from its previous step
                subgoal_achieved = self.prev_goals and obs['xy'] == self.prev_goals[k]
                # Assign an intrinsic reward if conditions are met, otherwise set it to 0.
                intrinsic_rewards.append(self._cfg.intrinsic_target_reward if subgoal_achieved else 0.0)
                # Select a new target point (next step on path).
                new_goals.append(path[1])

            # Set obstacle values to -1.0 in the observation.
            obs['obstacles'][obs['obstacles'] > 0] *= -1

            # Adding path to the observation, setting path values to +1.0.
            r = obs['obstacles'].shape[0] // 2
            for idx, (gx, gy) in enumerate(path):
                x, y = self.get_relative_xy(*obs['xy'], gx, gy, r)
                if x is not None and y is not None:
                    obs['obstacles'][x, y] = 1.0
                else:
                    break
            # print(obs['obstacles'])
        # Update the previous goals and intrinsic rewards for the next step.
        self.prev_goals = new_goals
        self.intrinsic_reward = intrinsic_rewards

        return observations

    @staticmethod
    def _is_turn(prev_action, curr_action):
        """判断是否为转弯（用于训练时 reward 惩罚）"""
        if prev_action == 0 or curr_action == 0:  # 停止不算转弯
            return False
        return prev_action != curr_action  # 方向改变即转弯

    def get_intrinsic_rewards(self, reward, actions=None):
        """计算 intrinsic reward：subgoal 奖励 + 转弯惩罚（训练时）"""
        for agent_idx, r in enumerate(reward):
            # 基础 reward：到达 subgoal 的奖励
            total_reward = self.intrinsic_reward[agent_idx]
            
            # 转弯惩罚：训练时对转弯施加负奖励，让模型学习避免转弯
            if self._cfg.turn_penalty_reward < 0 and actions is not None and self._prev_actions is not None:
                prev_action = self._prev_actions[agent_idx]
                curr_action = actions[agent_idx]
                if prev_action is not None and self._is_turn(prev_action, curr_action):
                    total_reward += self._cfg.turn_penalty_reward
            
            reward[agent_idx] = total_reward
        return reward

    def step(self, action):
        observation, reward, done, tr, info = self.env.step(action)
        # 更新上一个动作（用于检测转弯）
        if self._prev_actions is None:
            self._prev_actions = [None] * len(action)
        for agent_idx, a in enumerate(action):
            self._prev_actions[agent_idx] = a
        return self.observation(observation), self.get_intrinsic_rewards(reward, actions=action), done, tr, info

    def reset_state(self):
        self.re_plan.reset_states()
        self.re_plan._agent.add_grid_obstacles(self.get_global_obstacles(), self.get_global_agents_xy())

        self.prev_goals = None
        self.intrinsic_reward = None
        self._prev_actions = None  # 重置动作跟踪

    def reset(self, **kwargs):
        observations, infos = self.env.reset(**kwargs)
        self.reset_state()
        # 初始化动作跟踪
        if self._prev_actions is None:
            num_agents = len(observations) if isinstance(observations, list) else 1
            self._prev_actions = [None] * num_agents
        return self.observation(observations), infos


class CutObservationWrapper(ObservationWrapper):
    def __init__(self, env, target_observation_radius):
        super().__init__(env)
        self._target_obs_radius = target_observation_radius
        self._initial_obs_radius = self.env.observation_space['obstacles'].shape[0] // 2

        for key, value in self.observation_space.items():
            d = self._initial_obs_radius * 2 + 1
            if value.shape == (d, d):
                r = self._target_obs_radius
                self.observation_space[key] = Box(0.0, 1.0, shape=(r * 2 + 1, r * 2 + 1))

    def observation(self, observations):
        tr = self._target_obs_radius
        ir = self._initial_obs_radius
        d = ir * 2 + 1

        for obs in observations:
            for key, value in obs.items():
                if hasattr(value, 'shape') and value.shape == (d, d):
                    obs[key] = value[ir - tr:ir + tr + 1, ir - tr:ir + tr + 1]

        return observations


class ConcatPositionalFeatures(ObservationWrapper):

    def __init__(self, env):
        super().__init__(env)
        self.to_concat = []

        observation_space = Dict()
        full_size = self.env.observation_space['obstacles'].shape[0]

        for key, value in self.observation_space.items():
            if value.shape == (full_size, full_size):
                self.to_concat.append(key)
            else:
                observation_space[key] = value

        obs_shape = (len(self.to_concat), full_size, full_size)
        observation_space['obs'] = Box(0.0, 1.0, shape=obs_shape)
        self.to_concat.sort(key=self.key_comparator)
        self.observation_space = observation_space

    def observation(self, observations):
        for agent_idx, obs in enumerate(observations):
            main_obs = np.concatenate([obs[key][None] for key in self.to_concat])
            for key in self.to_concat:
                del obs[key]

            for key in obs:
                obs[key] = np.array(obs[key], dtype=np.float32)
            observations[agent_idx]['obs'] = main_obs.astype(np.float32)
        return observations

    @staticmethod
    def key_comparator(x):
        if x == 'obstacles':
            return '0_' + x
        elif 'agents' in x:
            return '1_' + x
        return '2_' + x


class AutoResetWrapper(gymnasium.Wrapper):
    def step(self, action):
        observations, rewards, terminated, truncated, infos = self.env.step(action)
        if all(terminated) or all(truncated):
            observations, _ = self.env.reset()
        return observations, rewards, terminated, truncated, infos
