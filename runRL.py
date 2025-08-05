import time
from stable_baselines3 import PPO
from car_env import CarEnv  # Make sure this path is correct

def main():
    # Initialize the CARLA environment
    env = CarEnv()

    # Load the trained PPO model
    model = PPO.load("ppo_carla_agent_final", env=env, device='cuda')

    # Run a single evaluation episode
    obs, _ = env.reset()
    terminated = False
    truncated = False

    while not (terminated or truncated):
        # Predict action from observation
        action, _ = model.predict(obs, deterministic=True)
        print(f'action: {action}')

        # Take a step in the environment
        obs, reward, terminated, truncated, info = env.step(action)

        # (Optional) Print reward info
        print(f"Reward: {reward:.2f}")

        # (Optional) Slow down to visualize in real-time
        time.sleep(0.05)

    # Clean up the environment
    env.close()

if __name__ == "__main__":
    main()
