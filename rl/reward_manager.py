"""verl reward manager that gives the reward function the global step of each sample.

verl puts global_steps in every rollout batch, but its NaiveRewardManager passes only
extra_info to compute_score. This manager copies global_steps into extra_info first;
rl/reward.py uses it to file the request under the training epoch or validation step.

Selected in the training YAML through reward.reward_manager (source: importlib).
"""
from verl import DataProto
from verl.experimental.reward_loop.reward_manager.naive import NaiveRewardManager


class StepRewardManager(NaiveRewardManager):
    async def run_single(self, data: DataProto) -> dict:
        for extra_info, step in zip(
                data.non_tensor_batch['extra_info'], data.non_tensor_batch['global_steps'], strict=True):
            extra_info['global_steps'] = int(step)
        # verl's @register types NaiveRewardManager as type[RewardManagerBase], hiding its run_single.
        return await super().run_single(data)  # pyright: ignore[reportAbstractUsage]
