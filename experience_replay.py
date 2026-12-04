from collections import deque 
import random 

class ReplayMemory() :
    
    # create FIFO queue ie experience replay
    def __init__(self, maxlen, seed = None) :
        self.memory = deque([], maxlen = maxlen)
    
    
    # method to add random samples ie experiences in the ER 
    def append(self, new_exp) :
        self.memory.append(new_exp)
      
    # method to get random samples (experiences)
    def sample(self, sample_size) :
        return random.sample(self.memory, sample_size) 
       
   
    # to calc len of the memory/ current buffer size 
    def __len__(self) :
        return len(self.memory)