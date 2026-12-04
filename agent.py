import flappy_bird_gymnasium
import gymnasium as gym 
from dqn import DQN # from dqn.py, we import the clas DQN
from experience_replay import ReplayMemory 
import itertools 
import yaml 
import torch
import torch.nn as nn 
import torch.optim as optim
import random
import os
import argparse


if torch.backends.mps.is_available() :
    device = "mps"
elif torch.cuda.is_available() :
    device = "cuda"
else :
    device = "cpu"        

RUNS_DIR = "runs"
os.makedirs(RUNS_DIR, exist_ok = True)


class Agent :
    
    def __init__(self, param_set) :
        self.param_set = param_set
        
        with open("parameters.yaml", "r") as f :
            all_params_set = yaml.safe_load(f)
            params = all_params_set[param_set]
        
        self.alpha = params["alpha"]
        self.gamma = params["gamma"]
        
        self.epsilon_init = params["epsilon_init"]
        self.epsilon_min = params["epsilon_min"]
        self.epsilon_decay = params["epsilon_decay"]
        
        self.replay_memory_size = params["replay_memory_size"]
        self.mini_batch_size = params["mini_batch_size"]
        
        self.reward_threshold = params["reward_threshold"]
        self.network_sync_rate = params["network_sync_rate"]
        
        self.loss_fnc = nn.MSELoss()
        self.optimizer = None    
        
        self.LOG_FILE = os.path.join(RUNS_DIR, f"{self.param_set}.log")
        self.MODEL_FILE = os.path.join(RUNS_DIR, f"{self.param_set}.pt")
        
    
    def run (self, is_training = True, render_game = False) : 
        env = gym.make("FlappyBird-v0", render_mode="human" if render_game else None)
        
        num_states = env.observation_space.shape[0] # input dim 
        num_actions = env.action_space.n # output dim
        
        policy_DQN = DQN(num_states, num_actions).to(device)

        if is_training :
            memory = ReplayMemory(self.replay_memory_size)
            epsilon = self.epsilon_init
            
            target_DQN = DQN(num_states, num_actions).to(device)
            # copy the wt & bias values form policy => target 
            target_DQN.load_state_dict(policy_DQN.state_dict())
            
            steps = 0
            self.optimizer = optim.Adam(policy_DQN.parameters(), lr = self.alpha) 
            best_reward = float("-inf")
        
        else :
            # in the testing mode, we load the best model ie w eload the best policy 
            policy_DQN.load_state_dict(torch.load(self.MODEL_FILE))
            policy_DQN.eval()
            
            
        for episode in itertools.count() :
            state, _ = env.reset()
            state = torch.tensor(state, dtype = torch.float, device = device)
            
            episode_reward = 0
            terminated = False
            
            while (not terminated and episode_reward < self.reward_threshold):
                if is_training and random.random() < epsilon :
                    action = env.action_space.sample() # explore
                    action = torch.tensor(action, dtype = torch.long, device = device)
                else :
                    with torch.no_grad() :
                        action = policy_DQN(state.unsqueeze(dim = 0)).squeeze().argmax()  # exploit
                    
                # Processing: here, we don't use truncated & treat terminated as done 
                next_state, reward, terminated, _, _= env.step(action.item())
                    
                episode_reward += reward
                    
                # create tensors 
                reward = torch.tensor(reward, dtype = torch.float, device = device)
                next_state = torch.tensor(next_state, dtype = torch.float, device = device)
                    
                if is_training :
                    memory.append((state, action, next_state, reward, terminated))
                    steps += 1
                      
                    
                state = next_state
                    
                
            print(f"episode = {episode+1} w total rewards = {episode_reward} & epsilon = {epsilon}")
            
            if is_training: 
                # epsilon decay, only done in training phase 
                epsilon = max(epsilon * self.epsilon_decay, self.epsilon_min)
                
                if episode_reward > best_reward : 
                    # in this case we wanna save our model 
                    log_msg = f"best reward = {episode_reward} for episode = {episode + 1}"
                    
                    with open(self.LOG_FILE, "a") as f :
                        f.write(log_msg + "\n")
                    
                    torch.save(policy_DQN.state_dict(), self.MODEL_FILE)
                    best_reward = episode_reward
            
            if is_training and len(memory) > self.mini_batch_size :
                # get sample 
                mini_batch = memory.sample(self.mini_batch_size)
                
                self.optimize(mini_batch, policy_DQN, target_DQN)
                
                # sync the network 
                if steps > self.network_sync_rate :
                    target_DQN.load_state_dict(policy_DQN.state_dict())
                    steps = 0
                        
                
        # env.close() -> we're gonna manually stop the training 
            
    def optimize (self, mini_batch, policy_DQN, target_DQN) :
        # getbatch of experiences 
        states, actions, next_states, rewards, terminations =  zip(*mini_batch) 
        
        states = torch.stack(states)
        actions = torch.stack(actions)
        next_states = torch.stack(next_states)
        
        rewards = torch.stack(rewards) if torch.is_tensor(rewards[0]) else torch.tensor(rewards, dtype=torch.float, device=device)
        terminations = torch.tensor(terminations, dtype=torch.float, device=device)

        # calculate target Q values -> if terminations = true => zero
        with torch.no_grad() : 
            target_q = rewards +(1-terminations) * self.gamma * target_DQN(next_states).max(dim = 1)[0] 
         
                    
        # calculate y_pred i.e. Q-values from current policy
        current_q = policy_DQN(states).gather(dim = 1, index = actions.unsqueeze(dim=1)).squeeze(dim = 1)
         

        # compute loss
        loss = self.loss_fnc(current_q, target_q)
        
        # optimize model        
        self.optimizer.zero_grad()
        loss.backward() # back prop
        self.optimizer.step() # update weight & bias values 
                    
  
if __name__ == "__main__" :
    # Parse command line inputs 
    parser = argparse.ArgumentParser(description='Train or test model.')
    parser.add_argument('hyperparameters', help='')
    parser.add_argument('--train', help='Training mode', action='store_true')
    args = parser.parse_args()
    
    dql = Agent(param_set=args.hyperparameters)
    
    if args.train :
        dql.run(is_training = True)
    else :
        dql.run(is_training = False, render_game = True)    
    


    