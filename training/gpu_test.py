import time
import torch
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from stable_baselines3 import SAC, PPO, TD3


# ------------------------------------------------------
# Simple Dummy Env
# ------------------------------------------------------
class SimpleDummyEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self):
        super().__init__()
        self.observation_space = spaces.Box(
            low=-1, high=1, shape=(8,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-1, high=1, shape=(4,), dtype=np.float32
        )

    def reset(self, *, seed=None, options=None):
        return np.zeros(8, dtype=np.float32), {}

    def step(self, action):
        obs = np.zeros(8, dtype=np.float32)
        return obs, 0.0, False, False, {}


# ------------------------------------------------------
# Policy output helpers
# ------------------------------------------------------
def get_actor_output(model, obs):
    # PPO: policy.forward() returns (distribution, value)
    if isinstance(model, PPO):
        logits, _ = model.policy.forward(obs)
        return logits

    # SAC, TD3: actor(obs) returns tensor
    return model.actor(obs)


def get_critic_loss(model, obs, action):
    if isinstance(model, PPO):
        return None  # PPO has no critic network we train manually

    # SAC/TD3 critics return (q1, q2)
    critic = model.critic
    q1, q2 = critic(obs, action)
    return (q1.mean() + q2.mean()) / 2


def get_actor_optimizer(model):
    if isinstance(model, PPO):
        return model.policy.optimizer
    else:
        return model.actor.optimizer


def get_critic_optimizer(model):
    if isinstance(model, PPO):
        return None
    else:
        return model.critic.optimizer


# ------------------------------------------------------
# Benchmark
# ------------------------------------------------------
def benchmark(model, device):
    print(f"\n=== {model.__class__.__name__} on {device} ===")

    model.policy.to(device)

    obs = torch.randn((1, model.observation_space.shape[0])).to(device)

    # warm-up
    for _ in range(5):
        _ = get_actor_output(model, obs)
    if device == "cuda":
        torch.cuda.synchronize()

    # -------------------------------
    # 1) Policy forward benchmark
    # -------------------------------
    start = time.time()
    for _ in range(2000):
        _ = get_actor_output(model, obs)
    if device == "cuda":
        torch.cuda.synchronize()
    forward_time = time.time() - start
    print(f"Policy forward x2000:  {forward_time:.4f} sec")

    # -------------------------------
    # 2) Actor backward benchmark
    # -------------------------------
    actor_opt = get_actor_optimizer(model)
    start = time.time()
    for _ in range(200):
        actor_opt.zero_grad()
        loss = get_actor_output(model, obs).mean()
        loss.backward()
        actor_opt.step()
    if device == "cuda":
        torch.cuda.synchronize()
    actor_time = time.time() - start
    print(f"Actor grad x200:       {actor_time:.4f} sec")

    # -------------------------------
    # 3) Critic backward benchmark
    # -------------------------------
    critic_opt = get_critic_optimizer(model)
    if critic_opt is None:
        print("Critic: N/A (PPO)")
        critic_time = None
    else:
        start = time.time()
        for _ in range(200):
            critic_opt.zero_grad()
            action = model.actor(obs)
            loss = get_critic_loss(model, obs, action)
            loss.backward()
            critic_opt.step()
        if device == "cuda":
            torch.cuda.synchronize()
        critic_time = time.time() - start
        print(f"Critic grad x200:      {critic_time:.4f} sec")

    return forward_time, actor_time, critic_time


# ------------------------------------------------------
# Run benchmark
# ------------------------------------------------------
env = SimpleDummyEnv()

models = {
    "SAC": SAC("MlpPolicy", env, verbose=0),
    "PPO": PPO("MlpPolicy", env, verbose=0),
    "TD3": TD3("MlpPolicy", env, verbose=0),
}

results = {}

for name, model in models.items():
    results[(name, "cpu")] = benchmark(model, "cpu")

if torch.cuda.is_available():
    for name, model in models.items():
        results[(name, "gpu")] = benchmark(model, "cuda")


# ------------------------------------------------------
# Summary
# ------------------------------------------------------
print("\n================ Final Summary ================")
for (name, dev), (f, a, c) in results.items():
    print(f"{name:4s} on {dev:3s}: forward={f:.4f}s | actor={a:.4f}s | critic={c}")
