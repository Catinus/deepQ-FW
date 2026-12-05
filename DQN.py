import torch as T
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import pandas as pd


class DQN(nn.Module):
    def __init__(self, lr, input_dim, fc1_dim, fc2_dim, n_actions, device=None):
        super(DQN, self).__init__()
        self.input_dim = input_dim
        self.fc1_dim = fc1_dim
        self.fc2_dim = fc2_dim
        self.n_actions = n_actions
        self.lr = lr

        self.fc1 = nn.Linear(*self.input_dim, self.fc1_dim)
        self.fc2 = nn.Linear(self.fc1_dim, self.fc2_dim)
        self.fc3 = nn.Linear(self.fc2_dim, self.n_actions)#output
        self.optimizer = optim.Adam(self.parameters(), lr=self.lr)
        self.loss = nn.MSELoss()
        if device is None:
            device = 'cuda' if T.cuda.is_available() else 'cpu'
        self.device = T.device(device)
        if self.device.type == 'cuda' and not T.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available in PyTorch.")
        self.to(self.device)

    def forward(self, state):
        x = F.relu(self.fc1(state)) #takes the state as input and passes it through the first fully connected layer followed by a ReLU activation function
        x = F.relu(self.fc2(x))
        actions = self.fc3(x)       #the output of the second fully connected layer is passed through another ReLU activation function and then through the final fully connected layer to produce the Q-values for each action 

        return actions

class Agent():
    def __init__(self, gamma, epsilon, lr, input_dims, batch_size, n_actions, max_mem_size=100000, eps_end=0.01, eps_dec=5e-4, replace_target_interval=100, device=None):
        self.gamma = gamma          #discount factor
        self.epsilon = epsilon      #decay rate for exploration
        self.eps_min = eps_end
        self.eps_dec = eps_dec
        self.lr = lr                #learning rate
        self.action_space = [i for i in range(n_actions)]
        self.input_dims = input_dims
        self.batch_size = batch_size
        self.n_actions = n_actions
        self.mem_size = max_mem_size
        self.mem_cntr = 0
        self.state_memory = np.zeros((self.mem_size, *input_dims), dtype=np.float32)
        self.new_state_memory = np.zeros((self.mem_size, *input_dims), dtype=np.float32)
        self.action_memory = np.zeros(self.mem_size, dtype=np.int64)
        self.reward_memory = np.zeros(self.mem_size, dtype=np.float32)
        self.terminal_memory = np.zeros(self.mem_size, dtype=np.bool)

        self.Q_eval = DQN(self.lr, n_actions=n_actions, input_dim=input_dims,
                          fc1_dim=256, fc2_dim=256, device=device)
        self.Q_target = DQN(self.lr, n_actions=n_actions, input_dim=input_dims,
                            fc1_dim=256, fc2_dim=256, device=self.Q_eval.device)
        self.Q_target.load_state_dict(self.Q_eval.state_dict())
        self.Q_target.eval()
        self.replace_target_interval = replace_target_interval
        self.learn_step_counter = 0

    def store_transition(self, state, action, reward, state_, done):
        index = self.mem_cntr % self.mem_size #index to store the transition in a circular manner
        self.state_memory[index] = state      
        self.new_state_memory[index] = state_
        self.reward_memory[index] = reward
        self.action_memory[index] = action
        self.terminal_memory[index] = done

        self.mem_cntr += 1

    def choose_action(self, observation):
        if np.random.random() > self.epsilon: #exploitation
            state = T.as_tensor(observation, dtype=T.float32, device=self.Q_eval.device).reshape(1, -1)
            actions = self.Q_eval.forward(state) #pass the state through the Q-network to get the Q-values for each action
            action = T.argmax(actions).item() #choose the action with the highest Q-value
        else: #explore with random action
            action = np.random.choice(self.action_space) #choose a random action from the action space

        return action

    def choose_actions(self, observations):
        observations = np.asarray(observations, dtype=np.float32)
        actions = np.empty(len(observations), dtype=np.int64)
        explore = np.random.random(len(observations)) <= self.epsilon
        actions[explore] = np.random.choice(self.action_space, size=np.count_nonzero(explore))

        exploit = ~explore
        if np.any(exploit):
            with T.inference_mode():
                states = T.as_tensor(
                    observations[exploit],
                    dtype=T.float32,
                    device=self.Q_eval.device,
                )
                actions[exploit] = self.Q_eval(states).argmax(dim=1).cpu().numpy()
        return actions.tolist()

    def learn(self):
        if self.mem_cntr < self.batch_size: #check if there are enough samples in the memory to perform learning
            return

        self.Q_eval.optimizer.zero_grad() #reset the gradients of the optimizer

        max_mem = min(self.mem_cntr, self.mem_size) #get the maximum number of samples in the memory
        batch = np.random.choice(max_mem, self.batch_size, replace=False) #sample a batch of transitions from the memory

        batch_index = T.arange(self.batch_size, dtype=T.long, device=self.Q_eval.device)

        state_batch = T.as_tensor(self.state_memory[batch], dtype=T.float32, device=self.Q_eval.device) #get the states from the sampled transitions
        reward_batch = T.as_tensor(self.reward_memory[batch], dtype=T.float32, device=self.Q_eval.device) #get the rewards from the sampled transitions
        terminal_flags = self.terminal_memory[batch]
        action_batch = T.as_tensor(self.action_memory[batch], dtype=T.long, device=self.Q_eval.device) #get the actions from the sampled transitions

        q_eval = self.Q_eval.forward(state_batch)[batch_index, action_batch] #get the Q-values for the actions taken in the sampled transitions
        if terminal_flags.all():
            # Terminal samples have no bootstrap value, so skip the target-network pass.
            q_target = reward_batch
        else:
            new_state_batch = T.as_tensor(self.new_state_memory[batch], dtype=T.float32, device=self.Q_eval.device)
            terminal_batch = T.as_tensor(terminal_flags, dtype=T.bool, device=self.Q_eval.device)
            with T.no_grad():
                q_next = self.Q_target.forward(new_state_batch) #get stable target Q-values for the next states
                q_next[terminal_batch] = 0.0 #set the Q-values for terminal states to 0

            q_target = reward_batch + self.gamma * T.max(q_next, dim=1)[0] #calculate the target Q-values using the Bellman equation, max returns value and index, we only need the value, so we use [0] to get the first element of the tuple

        loss = self.Q_eval.loss(q_target, q_eval).to(self.Q_eval.device) #calculate the loss between target and predicted Q-values
        loss.backward() #backpropagate the loss
        self.Q_eval.optimizer.step() #update the weights of the Q-network
        self.learn_step_counter += 1
        if self.learn_step_counter % self.replace_target_interval == 0:
            self.Q_target.load_state_dict(self.Q_eval.state_dict())

        self.epsilon = self.epsilon - self.eps_dec if self.epsilon > self.eps_min else self.eps_min #epsilon decrement

    