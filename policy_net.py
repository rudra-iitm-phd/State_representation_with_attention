import torch 
import torch.nn as nn
import torch.nn.functional as F
import numpy as np 

class Policy(nn.Module):
      def __init__(self, input_dim, n_actions, embedding_dim=256):
            super(Policy, self).__init__()

            self.input_dim = input_dim
            self.embedding_dim = embedding_dim
            self.output_dim = n_actions 

            self.policy_net = nn.Sequential(
                  nn.Linear(self.input_dim, self.output_dim)
                  # nn.ReLU(),
                  # nn.Linear(self.embedding_dim, self.output_dim)
            )

      def forward(self, categorical_probs):
            action_logits = self.policy_net(categorical_probs)
            action_probs = F.softmax(action_logits, dim = -1)
            return action_probs

