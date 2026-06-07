from follower.inference import FollowerInferenceConfig
from follower.preprocessing import PreprocessorConfig
# noinspection PyUnresolvedReferences
from utils import fix_num_threads_issue

import multiprocessing
from pathlib import Path

from sample_factory.utils.utils import log

try:
    from typing import Literal, Optional
except ImportError:
    from typing_extensions import Literal, Optional

from pydantic import Extra, Field


class FollowerConfigCPP(FollowerInferenceConfig, extra=Extra.forbid):
    name: Literal['FollowerLite'] = 'FollowerLite'
    num_process: int = 8
    num_threads: int = 8
    path_to_weights: str = "model/follower-lite/"
    preprocessing: PreprocessorConfig = PreprocessorConfig()


class FollowerConfigCPPTurnPenalty(FollowerConfigCPP, extra=Extra.forbid):
    """带转弯惩罚的 FollowerLite 配置：规划器对转弯施加代价，路径更平滑。
    注意：若使用默认 model/follower-lite（未用 turn_penalty_reward 训练），
    仅规划器少转弯，NN 未学过少转弯，执行时转弯数可能反而增多。要减少实际转弯，
    请用带转弯惩罚训练过的权重：--path_to_weights experiments/train_dir_tp/exp_tp 等。"""
    name: Literal['FollowerLiteTP'] = 'FollowerLiteTP'
    override_config: Optional[dict] = Field(default_factory=lambda: {"preprocessing": {"turn_penalty": 2.0}})


class FollowerInferenceCPP:
    def __init__(self, cfg: FollowerConfigCPP):
        self.cfg: FollowerConfigCPP = cfg

        # noinspection PyUnresolvedReferences
        import cppimport.import_hook
        # noinspection PyUnresolvedReferences
        from follower_cpp.follower import Follower
        # noinspection PyUnresolvedReferences
        from follower_cpp.config import Config

        self.algo = Follower()
        self.cpp_config = Config()
        self.cpp_config.obs_radius = self.cfg.training_config.environment.grid_config.obs_radius
        if self.cfg.num_threads > multiprocessing.cpu_count():
            log.warning(f'Setting num_threads to {multiprocessing.cpu_count()}, based on CPU count.')
            self.cfg.num_threads = multiprocessing.cpu_count()
        self.cpp_config.num_threads = self.cfg.num_threads
        self.cpp_config.use_static_cost = self.cfg.training_config.preprocessing.use_static_cost
        self.cpp_config.use_dynamic_cost = self.cfg.training_config.preprocessing.use_dynamic_cost
        self.cpp_config.reset_dynamic_cost = self.cfg.training_config.preprocessing.reset_dynamic_cost
        # 转弯惩罚：工业场景 agent 转弯缓慢，传递 turn_penalty 到 C++ 规划器
        self.cpp_config.turn_penalty = getattr(self.cfg.training_config.preprocessing, 'turn_penalty', 0.0)
        self.cpp_config.seed = self.cfg.seed
        # 若未用转弯惩罚训练过，提醒：仅规划器少转弯，NN 可能仍多转弯
        rw = getattr(self.cfg.training_config.preprocessing, 'turn_penalty_reward', 0.0)
        if self.cpp_config.turn_penalty > 0 and rw >= 0:
            log.warning(
                'FollowerLiteTP: 当前权重未使用 turn_penalty_reward 训练，执行时转弯数可能不会减少。'
                '建议用带转弯惩罚训练的 checkpoint（如 train_dir_tp 下的实验）并传 --path_to_weights'
            )

        w_dir = Path(self.cfg.path_to_weights)
        self.cpp_config.path_to_weights = str(w_dir / str(w_dir.name + '.onnx'))

    def full_act(self, episode_length):
        return self.algo.full_act(episode_length)

    def act(self, observations):
        if 'global_obstacles' in observations[0]:
            agents_xy = [obs['global_agent_xy'] for obs in observations]
            self.algo.init(self.cpp_config, observations[0]['global_obstacles'], agents_xy)

        xy = [o['xy'] for o in observations]
        target_xy = [o['target_xy'] for o in observations]
        actions = self.algo.act(xy, target_xy)
        return actions

    def reset_states(self):
        pass
