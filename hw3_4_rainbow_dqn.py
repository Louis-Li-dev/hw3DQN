import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from Gridworld import Gridworld

# Hyperparameters
GAMMA = 0.9
EPSILON_START = 1.0
EPSILON_END = 0.1
EPSILON_DECAY = 2000
LR = 1e-3
BATCH_SIZE = 32
MEM_SIZE = 2000
MAX_EPOCHS = 3000
SYNC_FREQ = 100

class DuelingDQN(nn.Module):
    def __init__(self, input_size, output_size):
        super(DuelingDQN, self).__init__()
        self.fc1 = nn.Linear(input_size, 150)
        self.fc2 = nn.Linear(150, 100)
        self.val_fc = nn.Linear(100, 1)
        self.adv_fc = nn.Linear(100, output_size)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        val = self.val_fc(x)
        adv = self.adv_fc(x)
        qvals = val + (adv - adv.mean(dim=1, keepdim=True))
        return qvals

class PrioritizedReplayBuffer:
    def __init__(self, capacity, alpha=0.6):
        self.capacity = capacity
        self.alpha = alpha
        self.buffer = []
        self.priorities = np.zeros((capacity,), dtype=np.float32)
        self.pos = 0

    def push(self, state, action, reward, next_state, done):
        max_prio = self.priorities.max() if self.buffer else 1.0
        
        if len(self.buffer) < self.capacity:
            self.buffer.append((state, action, reward, next_state, done))
        else:
            self.buffer[self.pos] = (state, action, reward, next_state, done)
            
        self.priorities[self.pos] = max_prio
        self.pos = (self.pos + 1) % self.capacity

    def sample(self, batch_size, beta=0.4):
        if len(self.buffer) == self.capacity:
            prios = self.priorities
        else:
            prios = self.priorities[:self.pos]
            
        probs = prios ** self.alpha
        probs /= probs.sum()
        
        indices = np.random.choice(len(self.buffer), batch_size, p=probs)
        samples = [self.buffer[idx] for idx in indices]
        
        total = len(self.buffer)
        weights = (total * probs[indices]) ** (-beta)
        weights /= weights.max()
        weights = np.array(weights, dtype=np.float32)
        
        state, action, reward, next_state, done = zip(*samples)
        return np.vstack(state), action, reward, np.vstack(next_state), done, indices, weights

    def update_priorities(self, batch_indices, batch_priorities):
        for idx, prio in zip(batch_indices, batch_priorities):
            self.priorities[idx] = prio

def get_state(env):
    return env.board.render_np().reshape(1, 64) + np.random.rand(1, 64)/10.0

def main():
    print("--- Running Mini-Rainbow DQN (Double + Dueling + PER) on Random Mode ---")
    
    env = Gridworld(size=4, mode='random')
    model = DuelingDQN(64, 4)
    target_model = DuelingDQN(64, 4)
    target_model.load_state_dict(model.state_dict())
    
    optimizer = optim.Adam(model.parameters(), lr=LR)
    memory = PrioritizedReplayBuffer(MEM_SIZE)
    
    action_set = ['u', 'd', 'l', 'r']
    epsilon = EPSILON_START
    beta = 0.4
    
    losses = []
    rewards_log = []
    
    for epoch in range(MAX_EPOCHS):
        env = Gridworld(size=4, mode='random') 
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
            
            if len(memory.buffer) > BATCH_SIZE:
                batch_state, batch_action, batch_reward, batch_next_state, batch_done, indices, weights = memory.sample(BATCH_SIZE, beta)
                
                batch_state_t = torch.Tensor(batch_state)
                batch_next_state_t = torch.Tensor(batch_next_state)
                batch_reward_t = torch.Tensor(batch_reward)
                batch_action_t = torch.LongTensor(batch_action)
                batch_done_t = torch.Tensor(batch_done)
                weights_t = torch.Tensor(weights)
                
                qval = model(batch_state_t)
                x = qval.gather(1, batch_action_t.unsqueeze(1)).squeeze(1)
                
                with torch.no_grad():
                    # Double DQN
                    next_actions = torch.argmax(model(batch_next_state_t), dim=1)
                    qval_next = target_model(batch_next_state_t)
                    max_qval_next = qval_next.gather(1, next_actions.unsqueeze(1)).squeeze(1)
                
                y = batch_reward_t + GAMMA * max_qval_next * (1 - batch_done_t)
                
                loss_per_item = (x - y) ** 2
                loss = (loss_per_item * weights_t).mean()
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                # Update PER
                prios = loss_per_item.detach().numpy() + 1e-5
                memory.update_priorities(indices, prios)
                
                losses.append(loss.item())
                
        rewards_log.append(epoch_reward)
                
        if epoch % SYNC_FREQ == 0:
            target_model.load_state_dict(model.state_dict())
            
        if epsilon > EPSILON_END:
            epsilon -= (EPSILON_START - EPSILON_END) / EPSILON_DECAY
            
        beta = min(1.0, beta + (1.0 - 0.4) / MAX_EPOCHS)
            
        if epoch % 100 == 0:
            avg_loss = np.mean(losses[-100:]) if len(losses)>0 else 0
            avg_reward = np.mean(rewards_log[-100:]) if len(rewards_log)>0 else 0
            print(f"Epoch {epoch}, Loss: {avg_loss:.4f}, Reward: {avg_reward:.2f}, Epsilon: {epsilon:.2f}, Beta: {beta:.2f}")

    print("Training Finished for Mini-Rainbow DQN!")
    
    import matplotlib.pyplot as plt
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    
    downsampled_loss = [np.mean(losses[i:i+100]) for i in range(0, len(losses), 100)]
    plt.plot(downsampled_loss, label='Loss')
    plt.xlabel('Steps (x100)')
    plt.ylabel('Loss')
    plt.title('Mini-Rainbow DQN Loss')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    smoothed_rewards = [np.mean(rewards_log[max(0, i-50):i+1]) for i in range(len(rewards_log))]
    plt.plot(smoothed_rewards, label='Smoothed Reward', color='purple')
    plt.xlabel('Epochs')
    plt.ylabel('Total Reward')
    plt.title('Mini-Rainbow DQN Reward')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('hw3_4_curve.png')
    print("Convergence curve saved as 'hw3_4_curve.png'")
    
if __name__ == '__main__':
    main()
