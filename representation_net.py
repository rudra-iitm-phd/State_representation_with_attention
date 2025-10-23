import torch
import torch.nn as nn
import torch.nn.functional as F

class FeatureSelfAttention(nn.Module):
    def __init__(self, input_dim, embed_dim, num_heads):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        self.embed = nn.Linear(input_dim, embed_dim)
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x):
        """
        x: Tensor of shape [B, input_dim]
        """
        if x.dim() == 1:
            x = x.unsqueeze(0)  # handle single vector
        if x.dim() == 2 and x.shape[1] == 1:
            x = x.squeeze(-1)   # ensure correct shape if input is [B, 1]
        
        B = x.shape[0]
        e = self.embed(x)  # [B, embed_dim]

        # Self-attention over features (treating embed_dim as sequence length = 1)
        Q = self.q_proj(e).view(B, 1, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(e).view(B, 1, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(e).view(B, 1, self.num_heads, self.head_dim).transpose(1, 2)

        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_output = torch.matmul(attn_weights, V)

        attn_output = attn_output.transpose(1, 2).contiguous().view(B, -1)
        phi_x = self.out_proj(attn_output)  # [B, embed_dim]
        return phi_x

    def predict(self, phi_x, context):
        """
        phi_x: [B, embed_dim]
        context: [B, embed_dim]
        Uses cross-attention to generate phi_x'
        """
        if phi_x.dim() == 1:
            phi_x = phi_x.unsqueeze(0)
        if context.dim() == 1:
            context = context.unsqueeze(0)

        B = phi_x.shape[0]

        Q = self.q_proj(phi_x).view(B, 1, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(context).view(B, 1, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(context).view(B, 1, self.num_heads, self.head_dim).transpose(1, 2)

        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_output = torch.matmul(attn_weights, V)

        attn_output = attn_output.transpose(1, 2).contiguous().view(B, -1)
        phi_x_prime = self.out_proj(attn_output)
        return phi_x_prime
