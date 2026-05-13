import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import random
from Gridworld import Gridworld
import matplotlib.pyplot as plt

# Hyperparameters
GAMMA = 0.9
EPSILON_START = 1.0
EPSILON_END = 0.1
EPSILON_DECAY = 1000
LR = 1e-3
BATCH_SIZE = 32
MEM_SIZE = 1000
MAX_EPOCHS = 1000

class DQN(nn.Module):
    def __init__(self, input_size, output_size):
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(input_size, 150)
        self.fc2 = nn.Linear(150, 100)
        self.fc3 = nn.Linear(100, output_size)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
        
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = zip(*batch)
        return np.vstack(state), action, reward, np.vstack(next_state), done
        
    def __len__(self):
        return len(self.buffer)

def get_state(env):
    state = env.board.render_np().reshape(1, 64) + np.random.rand(1, 64)/10.0
    return state

def main():
    env = Gridworld(size=4, mode='static')
    model = DQN(64, 4)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()
    memory = ReplayBuffer(MEM_SIZE)
    
    action_set = ['u', 'd', 'l', 'r']
    epsilon = EPSILON_START
    
    losses = []
    rewards_log = []
    
    for epoch in range(MAX_EPOCHS):
        env = Gridworld(size=4, mode='static') # Reset env
        state = get_state(env)
        status = 1
        epoch_reward = 0
        
        while status == 1:
            if random.random() < epsilon:
                action_idx = random.randint(0, 3)
            else:
                with torch.no_grad():
                    qval = model(torch.Tensor(state))
                action_idx = torch.argmax(qval).item()
                
            action = action_set[action_idx]
            env.makeMove(action)
            reward = env.reward()
            epoch_reward += reward
            next_state = get_state(env)
            
            if reward == -1: # Game not over
                status = 1
                done = 0
            else:
                status = 0
                done = 1
                
            memory.push(state, action_idx, reward, next_state, done)
            state = next_state
            
            if len(memory) > BATCH_SIZE:
                batch_state, batch_action, batch_reward, batch_next_state, batch_done = memory.sample(BATCH_SIZE)
                
                batch_state_t = torch.Tensor(batch_state)
                batch_next_state_t = torch.Tensor(batch_next_state)
                batch_reward_t = torch.Tensor(batch_reward)
                batch_action_t = torch.LongTensor(batch_action)
                batch_done_t = torch.Tensor(batch_done)
                
                qval = model(batch_state_t)
                with torch.no_grad():
                    qval_next = model(batch_next_state_t)
                
                max_qval_next, _ = torch.max(qval_next, dim=1)
                y = batch_reward_t + GAMMA * max_qval_next * (1 - batch_done_t)
                
                x = qval.gather(1, batch_action_t.unsqueeze(1)).squeeze(1)
                
                loss = criterion(x, y)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                losses.append(loss.item())
                
        rewards_log.append(epoch_reward)
                
        if epsilon > EPSILON_END:
            epsilon -= (EPSILON_START - EPSILON_END) / EPSILON_DECAY
            
        if epoch % 100 == 0:
            avg_loss = np.mean(losses[-100:]) if len(losses)>0 else 0
            avg_reward = np.mean(rewards_log[-100:]) if len(rewards_log)>0 else 0
            print(f"Epoch {epoch}, Loss: {avg_loss:.4f}, Reward: {avg_reward:.2f}, Epsilon: {epsilon:.2f}")

    print("Training Finished!")
    
    # Plotting
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(losses, label='Loss')
    plt.xlabel('Steps')
    plt.ylabel('Loss')
    plt.title('Naive DQN Loss Curve')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    # Smooth the reward
    smoothed_rewards = [np.mean(rewards_log[max(0, i-50):i+1]) for i in range(len(rewards_log))]
    plt.plot(smoothed_rewards, label='Smoothed Reward', color='orange')
    plt.xlabel('Epochs')
    plt.ylabel('Total Reward')
    plt.title('Naive DQN Reward Curve')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('hw3_1_curve.png')
    print("Convergence curve saved as 'hw3_1_curve.png'")
    
if __name__ == '__main__':
    main()
