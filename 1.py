import numpy as np
np.bool8 = np.bool_  # 兼容 NumPy 2.x

import gym

env = gym.make('CartPole-v0', render_mode='human')
state, info = env.reset()
done = False

while not done:
    action = np.random.choice([0, 1])
    next_state, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated

env.close()