import torch
from torch import nn
from torch.nn import functional as F

## AI Papers:
## Research papers: Attention Is All You Need: https://arxiv.org/pdf/1706.03762
## Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning: https://arxiv.org/pdf/1506.02142

# 10 Million parameters, GPT-3 is 175 Billion parameters :D
# data set ~1 million tokens, GPT-3 is 400 Billion tokens
batch_size = 64
block_size = 256
max_iters = 5000
eval_interval = 500
learning_rate = 3e-4
device = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_iters = 200
train_percent = 0.9 # 10% for validation, the rest for training
n_embed = 384
n_head = 6
n_layers = 6
dropout = 0.2

print("Using device:", device)
if device == 'cuda':
    print("CUDA version (PyTorch build):", torch.version.cuda)
    print("GPU:", torch.cuda.get_device_name(0))

torch.manual_seed(1337) # fixed seed for testing

with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

# get unique characters from text
chars = sorted(list(set(text)))
vocab_size = len(chars)

# map all of the characters to integers
stoi = { ch:i for i,ch in enumerate(chars)}
itos = { i:ch for i,ch in enumerate(chars) }

# create encoder and decoder
encode = lambda s: [stoi[c] for c in s] # string to int
decode = lambda l: ''.join([itos[i] for i in l]) # int to string

# train data and test splits
data = torch.tensor(encode(text), dtype=torch.long)
n = int(train_percent * len(data))
train_data = data[:n]
val_data = data[n:]


# load a batch of data
def get_batch(split):
    # gen a small batch of data from the split
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    return x.to(device), y.to(device)

# evaluate the loss
@torch.no_grad() # no need to call backward() on this function
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out


class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embed, head_size, bias=False)
        self.query = nn.Linear(n_embed, head_size, bias=False)
        self.value = nn.Linear(n_embed, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size))) # tril is a lower triangular matrix
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x) # (B, T, C)
        q = self.query(x) # (B, T, C)

        # compare the attention scores to the causal mask/affinities
        # normalize the query and key to get the attention scores
        weights = q @ k.transpose(-2, -1) * C**-0.5 # (B, T, C) @ (B, C, T) -> (B, T, T)
        weights = weights.masked_fill(self.tril[:T, :T] == 0, float('-inf')) # (B, T, T)
        
        weights = F.softmax(weights, dim=-1) # (B, T, T)
        weights = self.dropout(weights)

        # perform the weighted aggregation of the values
        values = self.value(x) # (B, T, C)
        out = weights @ values # (B, T, T) @ (B, T, C) -> (B, T, C)
        return out # (B, T, C)

class MultiHeadAttention(nn.Module):

    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(n_embed, n_embed)
        self.dropout = nn.Dropout(dropout) # dropout to prevent overfitting

    def forward(self, x):
        out = torch.cat([head(x) for head in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out

class FeedForward(nn.Module):

    def __init__(self, n_embed):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embed, 4 * n_embed),
            nn.ReLU(),
            nn.Linear(4 * n_embed, n_embed),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, n_embed, n_heads):
        # n_embed: embedding dimension, n_heads: number of attention heads
        super().__init__()
        head_size = n_embed // n_heads
        self.sa = MultiHeadAttention(n_heads, head_size)
        self.ffwd = FeedForward(n_embed)
        self.ln1 = nn.LayerNorm(n_embed) # pre norm formulation
        self.ln2 = nn.LayerNorm(n_embed) 
    
    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

# bigram language model
class BigramLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()
        # each token reads directly off the logits for the next token from our lookup
        self.token_embedding_table = nn.Embedding(vocab_size, n_embed)
        self.position_embedding_table = nn.Embedding(block_size, n_embed)
        self.blocks = nn.Sequential(*[Block(n_embed, n_head) for _ in range(n_layers)])
        self.ln = nn.LayerNorm(n_embed) # final layer normalization
        # self.sa_head = MultiHeadAttention(4, n_embed//4) # 4 heads of 8 dimension each
        # self.ffwd = FeedForward(n_embed)
        self.lm_head = nn.Linear(n_embed, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape

        # index and targets are both (B, T) tensors of integers
        token_embeddings = self.token_embedding_table(idx) # B, T, C
        position_embeddings = self.position_embedding_table(torch.arange(T, device=device)) # T, C, ints from 0 to T-1
        x = token_embeddings + position_embeddings # B, T, C
        x = self.blocks(x)
        # x = self.sa_head(x) # apply one head of self-attention
        # x = self.ffwd(x) # apply the feedforward network, give tokens proper time to develop
        logits = self.lm_head(x) # B, T, vocab_size

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)
        
        return logits, loss

    def generate(self, idx, max_new_tokens):
        # idx is (B, T) array of indicies in the current context
        for _ in range(max_new_tokens):
            # crop idx to the last block_size tokens
            idx_cond = idx[:, -block_size:]
            # get the predications
            logits, loss = self(idx_cond)
            # focus on the last time step
            logits = logits[:, -1, :] # becomes (B, C)
            # apply softmax to get probabilities
            probs = F.softmax(logits, dim=-1) # (B, C)
            # sample from the distribution
            idx_next = torch.multinomial(probs, num_samples =1) # (B, 1)
            idx = torch.cat((idx, idx_next), dim=1) # (B, T+1)
        return idx

model = BigramLanguageModel().to(device)
m = model  # same module; used for generate()

# create the torch optimizer
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)


for iter in range(max_iters):
    # check loss:
    if iter % eval_interval == 0:
        losses = estimate_loss()
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    # sample a batch of data
    xb, yb = get_batch('train')

    # evalute the loss
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

context = torch.zeros((1,1), dtype=torch.long, device=device)
print(decode(m.generate(context, max_new_tokens=500)[0].tolist()))

