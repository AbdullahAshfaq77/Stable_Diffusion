import torch 
from torch import nn
from torch.nn import functional as F

class SelfAttention(nn.Module):
    def __init__(self, n_heads:int , d_embed :int , in_proj_bias=True , out_proj_bias=True):
        super(). __init__()
        if n_heads <= 0 or d_embed % n_heads:
            raise ValueError("d_embed must be divisible by a positive n_heads")
        
        
        self.q_proj = nn.Linear(d_embed, d_embed, bias=in_proj_bias)
        self.k_proj = nn.Linear(d_embed, d_embed, bias=in_proj_bias)
        self.v_proj = nn.Linear(d_embed, d_embed, bias=in_proj_bias)
        self.out_proj = nn.Linear(d_embed , d_embed , bias = out_proj_bias)
        self.n_heads = n_heads
        self.d_head = d_embed // n_heads
        
    def forward(self, x:torch.Tensor , casual_mask=False):
        
        input_shape = x.shape
        
        batch_size , sequence_length , _ = input_shape
        
        intermediate_shape = (batch_size, sequence_length, self.n_heads, self.d_head)
        
        q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        q = q.view(intermediate_shape).transpose(1,2)
        k = k.view(intermediate_shape).transpose(1,2)
        v= v.view(intermediate_shape).transpose(1,2)
        
        output = F.scaled_dot_product_attention(q, k, v, is_causal=casual_mask)
        output = output.transpose(1,2)
        output = output.reshape(input_shape)
        output = self.out_proj(output)
        return output

class CrossAttention(nn.Module):
    def __init__(self, n_heads: int, d_embed: int, d_cross: int,
                 in_proj_bias=True, out_proj_bias=True):
        super().__init__()
        if n_heads <= 0 or d_embed % n_heads:
            raise ValueError("d_embed must be divisible by a positive n_heads")
        self.q_proj = nn.Linear(d_embed, d_embed, bias=in_proj_bias)
        self.k_proj = nn.Linear(d_cross, d_embed, bias=in_proj_bias)
        self.v_proj = nn.Linear(d_cross, d_embed, bias=in_proj_bias)
        self.out_proj = nn.Linear(d_embed , d_embed , bias=out_proj_bias)
        self.n_heads = n_heads
        self.d_head = d_embed // n_heads

    def forward(self,x,y):

        input_shape = x.shape
        batch_size , sequence_length , _ = input_shape

        query_shape = (batch_size , sequence_length , self.n_heads , self.d_head)
        context_shape = (batch_size , -1 , self.n_heads , self.d_head)

        q = self.q_proj(x)
        k = self.k_proj(y)
        v = self.v_proj(y)

        q = q.view(query_shape).transpose(1 , 2)
        k = k.view(context_shape).transpose(1 , 2)
        v = v.view(context_shape).transpose(1 , 2)

        output = F.scaled_dot_product_attention(q, k, v)

        output = output.transpose(1,2).contiguous().view(input_shape)
        output = self.out_proj(output)

        return output

