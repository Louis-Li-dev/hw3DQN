import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import random
import argparse
from Gridworld import Gridworld

# Hyperparameters
GAMMA = 0.9
EPSILON_START = 1.0
EPSILON_END = 0.1
EPSILON_DECAY = 1000
LR = 1e-3
BATCH_SIZE = 32
MEM_SIZE = 1000
MAX_EPOCHS = 1500
SYNC_FREQ = 50 # How often to sync target network

class DuelingDQN(nn.Module):
    def __init__(self, input_size, output_size):
        super(DuelingDQN, self).__init__()
        self.fc1 = nn.Linear(input_size, 150)
        self.fc2 = nn.Linear(150, 100)
        
        # Value stream
        self.val_fc = nn.Linear(100, 1)
        # Advantage stream
        self.adv_fc = nn.Linear(100, output_size)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        
        val = self.val_fc(x)
        adv = self.adv_fc(x)
        
        # Q(s,a) = V(s) + (A(s,a) - mean(A))
        qvals = val + (adv - adv.mean(dim=1, keepdim=True))
        return qvals

class StandardDQN(nn.Module):
    def __init__(self, input_size, output_size):
        super(StandardDQN, self).__init__()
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
    return env.board.render_np().reshape(1, 64) + np.random.rand(1, 64)/10.0

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--variant', type=str, default='double', choices=['double', 'dueling'], help='DQN variant to run')
    args = parser.parse_args()
    
    print(f"--- Running {args.variant.capitalize()} DQN ---")
    
    # Mode is 'player' for HW3-2
    env = Gridworld(size=4, mode='player')
    
    if args.variant == 'dueling':
        model = DuelingDQN(64, 4)
        target_model = DuelingDQN(64, 4)
    else:
        model = StandardDQN(64, 4)
        target_model = StandardDQN(64, 4)
        
    target_model.load_state_dict(model.state_dict())
    
    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()
    memory = ReplayBuffer(MEM_SIZE)
    
    action_set = ['u', 'd', 'l', 'r']
    epsilon = EPSILON_START
    
    losses = []
    rewards_log = []
    
    for epoch in range(MAX_EPOCHS):
        env = Gridworld(size=4, mode='player') 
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
            
            if reward == -1: 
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
                x = qval.gather(1, batch_action_t.unsqueeze(1)).squeeze(1)
                
                with torch.no_grad():
                    if args.variant == 'double':
                        # Double DQN: action selected by main model, evaluated by target model
                        next_actions = torch.argmax(model(batch_next_state_t), dim=1)
                        qval_next = target_model(batch_next_state_t)
                        max_qval_next = qval_next.gather(1, next_actions.unsqueeze(1)).squeeze(1)
                    else:
                        # Standard Target DQN (used here for Dueling comparison)
                        qval_next = target_model(batch_next_state_t)
                        max_qval_next, _ = torch.max(qval_next, dim=1)
                
                y = batch_reward_t + GAMMA * max_qval_next * (1 - batch_done_t)
                
                loss = criterion(x, y)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                losses.append(loss.item())
                
        rewards_log.append(epoch_reward)
        if epoch % SYNC_FREQ == 0:
            target_model.load_state_dict(model.state_dict())
            
        if epsilon > EPSILON_END:
            epsilon -= (EPSILON_START - EPSILON_END) / EPSILON_DECAY
            
        if epoch % 100 == 0:
            avg_loss = np.mean(losses[-100:]) if len(losses)>0 else 0
            avg_reward = np.mean(rewards_log[-100:]) if len(rewards_log)>0 else 0
            print(f"Epoch {epoch}, Loss: {avg_loss:.4f}, Reward: {avg_reward:.2f}, Epsilon: {epsilon:.2f}")

    print(f"Training Finished for {args.variant} DQN!")
    
    import matplotlib.pyplot as plt
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(losses, label='Loss')
    plt.xlabel('Steps')
    plt.ylabel('Loss')
    plt.title(f'{args.variant.capitalize()} DQN Loss')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    smoothed_rewards = [np.mean(rewards_log[max(0, i-50):i+1]) for i in range(len(rewards_log))]
    plt.plot(smoothed_rewards, label='Smoothed Reward', color='green')
    plt.xlabel('Epochs')
    plt.ylabel('Total Reward')
    plt.title(f'{args.variant.capitalize()} DQN Reward')
    plt.legend()
    
    plt.tight_layout()
    filename = f'hw3_2_{args.variant}_curve.png'
    plt.savefig(filename)
    print(f"Convergence curve saved as '{filename}'")
    
if __name__ == '__main__':
    main()
