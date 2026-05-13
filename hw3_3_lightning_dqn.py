import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import random
import pytorch_lightning as pl
from Gridworld import Gridworld
from torch.utils.data import IterableDataset, DataLoader

# Hyperparameters
GAMMA = 0.9
EPSILON_START = 1.0
EPSILON_END = 0.1
EPSILON_DECAY = 2000
LR = 1e-3
BATCH_SIZE = 64
MEM_SIZE = 2000
MAX_STEPS = 50000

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

class RLDataset(IterableDataset):
    def __init__(self, buffer, sample_size):
        self.buffer = buffer
        self.sample_size = sample_size

    def __iter__(self):
        if len(self.buffer) < self.sample_size:
            return iter([])
        states, actions, rewards, next_states, dones = self.buffer.sample(self.sample_size)
        for i in range(self.sample_size):
            yield states[i], actions[i], rewards[i], next_states[i], dones[i]

class LightningDQN(pl.LightningModule):
    def __init__(self):
        super(LightningDQN, self).__init__()
        self.env = Gridworld(size=4, mode='random')
        self.memory = ReplayBuffer(MEM_SIZE)
        self.epsilon = EPSILON_START
        self.action_set = ['u', 'd', 'l', 'r']
        
        # Q-Network
        self.net = nn.Sequential(
            nn.Linear(64, 150),
            nn.ReLU(),
            nn.Linear(150, 100),
            nn.ReLU(),
            nn.Linear(100, 4)
        )
        self.criterion = nn.MSELoss()
        
        self.losses = []
        self.epoch_rewards = []
        self.current_epoch_reward = 0
        
        # Populate buffer with initial random steps
        self.populate_buffer(100)
        self.state = self.get_state()
        
    def get_state(self):
        return self.env.board.render_np().reshape(1, 64) + np.random.rand(1, 64)/10.0

    def populate_buffer(self, steps):
        state = self.get_state()
        for _ in range(steps):
            action_idx = random.randint(0, 3)
            action = self.action_set[action_idx]
            self.env.makeMove(action)
            reward = self.env.reward()
            next_state = self.get_state()
            done = 1 if reward != -1 else 0
            
            self.memory.push(state, action_idx, reward, next_state, done)
            if done:
                self.env = Gridworld(size=4, mode='random')
                state = self.get_state()
            else:
                state = next_state

    def forward(self, x):
        return self.net(x)

    def play_step(self):
        if random.random() < self.epsilon:
            action_idx = random.randint(0, 3)
        else:
            with torch.no_grad():
                qval = self(torch.Tensor(self.state).to(self.device))
            action_idx = torch.argmax(qval).item()
            
        action = self.action_set[action_idx]
        self.env.makeMove(action)
        reward = self.env.reward()
        next_state = self.get_state()
        done = 1 if reward != -1 else 0
        
        self.memory.push(self.state, action_idx, reward, next_state, done)
        
        if done:
            self.env = Gridworld(size=4, mode='random')
            self.state = self.get_state()
            self.epoch_rewards.append(self.current_epoch_reward)
            self.current_epoch_reward = 0
        else:
            self.state = next_state
            self.current_epoch_reward += reward
            
        if self.epsilon > EPSILON_END:
            self.epsilon -= (EPSILON_START - EPSILON_END) / EPSILON_DECAY
            
        return reward

    def training_step(self, batch, batch_idx):
        self.play_step()
        
        states, actions, rewards, next_states, dones = batch
        states = states.float()
        next_states = next_states.float()
        rewards = rewards.float()
        actions = actions.long()
        dones = dones.float()
        
        qvals = self(states)
        qval = qvals.gather(1, actions.unsqueeze(1)).squeeze(1)
        
        with torch.no_grad():
            qvals_next = self(next_states)
            max_qval_next, _ = torch.max(qvals_next, dim=1)
            
        y = rewards + GAMMA * max_qval_next * (1 - dones)
        
        loss = self.criterion(qval, y)
        self.log('train_loss', loss, prog_bar=True)
        self.losses.append(loss.item())
        return loss

    def configure_optimizers(self):
        optimizer = optim.Adam(self.parameters(), lr=LR)
        # Training Tip: Learning Rate Scheduling
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=1000, gamma=0.9)
        return [optimizer], [scheduler]

    def train_dataloader(self):
        dataset = RLDataset(self.memory, BATCH_SIZE)
        return DataLoader(dataset, batch_size=BATCH_SIZE)

def main():
    model = LightningDQN()
    
    # Training Tip: Gradient Clipping (gradient_clip_val)
    # Set logger=False to bypass TensorBoard/TensorFlow numpy compatibility issues
    # Set enable_checkpointing=False to bypass Windows PermissionError on file deletion
    trainer = pl.Trainer(max_steps=MAX_STEPS, gradient_clip_val=1.0, logger=False, enable_checkpointing=False)
    trainer.fit(model)
    
    import matplotlib.pyplot as plt
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    
    # Downsample loss for plotting due to many steps
    downsampled_loss = [np.mean(model.losses[i:i+100]) for i in range(0, len(model.losses), 100)]
    plt.plot(downsampled_loss, label='Loss')
    plt.xlabel('Steps (x100)')
    plt.ylabel('Loss')
    plt.title('Lightning DQN Loss')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    smoothed_rewards = [np.mean(model.epoch_rewards[max(0, i-50):i+1]) for i in range(len(model.epoch_rewards))]
    plt.plot(smoothed_rewards, label='Smoothed Reward', color='red')
    plt.xlabel('Episodes')
    plt.ylabel('Total Reward')
    plt.title('Lightning DQN Reward')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('hw3_3_curve.png')
    print("Convergence curve saved as 'hw3_3_curve.png'")

if __name__ == '__main__':
    main()
