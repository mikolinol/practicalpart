import numpy as np


class MarketEnv:
    def __init__(self, states, anomalies, window_size=500):
        self.states = states
        self.anomalies = anomalies
        self.window_size = window_size
        self.n_actions = 2  # 0: wait, 1: detect
        self.t = 0
        self.start_t = 0

    def reset(self):
        self.start_t = np.random.randint(0, len(self.states) - self.window_size)
        self.t = self.start_t
        return self.states[self.t]

    def step(self, action):
        # reward shaping
        if action == 1:  # detect anomaly
            if self.anomalies[self.t] == 1:
                reward = +5      # раннее и правильное обнаружение
            else:
                reward = -1      # ложная тревога
        else:  # action == 0, wait
            if self.anomalies[self.t] == 1:
                reward = -2      # пропущена аномалия
            else:
                reward = 0       # корректное ожидание

        self.t += 1
        done = self.t >= self.start_t + self.window_size

        if not done:
            next_state = self.states[self.t]
        else:
            next_state = self.states[self.start_t + self.window_size - 1]

        return next_state, reward, done
