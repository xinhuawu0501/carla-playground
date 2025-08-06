from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.vec_env import DummyVecEnv, VecTransposeImage, VecNormalize
from stable_baselines3.common.callbacks import CheckpointCallback
from car_env import CarEnv
import os

save_path = "carla_checkpoints"
os.makedirs(save_path, exist_ok=True)

# Instantiate the CheckpointCallback
# It will save a checkpoint every `save_freq` steps
# The saved models will be named using a prefix, e.g., "rl_model_5000_steps.zip"
checkpoint_callback = CheckpointCallback(
    save_freq=5000,
    save_path=save_path,
    name_prefix="ppo_carla_agent"
)


raw_env = CarEnv()
env = DummyVecEnv([lambda: raw_env])
env = VecTransposeImage(env)  # Puts image channel last (HxWxC)
env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.0, norm_obs_keys=["velocity"])
check_env(raw_env)  # Optional: sanity check for Gym API compliance

model = PPO(
    "MultiInputPolicy",
    env,
    n_steps=2048,           # Larger batch helps stabilize learning
    batch_size=64,
    gae_lambda=0.95,
    gamma=0.99,
    n_epochs=10,
    ent_coef=0.01,          # Encourage exploration
    learning_rate=3e-4,     # Or use a scheduler
    clip_range=0.2,
    vf_coef=0.5,
    max_grad_norm=0.5,
    verbose=1,
    device='cuda'
)
model.learn(total_timesteps=2_000_000, callback=checkpoint_callback)

# Save model
model.save("ppo_carla_agent_final")

env.close()