"""verl reward manager that gives the reward function the global step of each sample.

verl puts global_steps in every rollout batch, but its NaiveRewardManager passes only
extra_info to compute_score. This manager copies global_steps into extra_info as
trainer_step first; rl/reward.py uses it to file the request under the training epoch or
validation step. The key is not global_steps because NaiveRewardManager then merges the
rollout's extra_fields into extra_info, and the vLLM server puts its weight version there
under global_steps (one step behind the trainer during training), which would overwrite it.

Selected in the training YAML through reward.reward_manager (source: importlib).
"""
from verl import DataProto
from verl.experimental.reward_loop.reward_manager.naive import NaiveRewardManager


class StepRewardManager(NaiveRewardManager):
    async def run_single(self, data: DataProto) -> dict:
        for extra_info, step in zip(
                data.non_tensor_batch['extra_info'], data.non_tensor_batch['global_steps'], strict=True):
            extra_info['trainer_step'] = int(step)
        # verl's @register types NaiveRewardManager as type[RewardManagerBase], hiding its run_single.
        return await super().run_single(data)  # pyright: ignore[reportAbstractUsage]
