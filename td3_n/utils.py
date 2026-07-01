import numpy as np
import torch


class ReplayBuffer(object):
    def __init__(self, state_dim, action_dim, max_size=int(1e6)):
        self.max_size = max_size
        self.ptr = 0
        self.size = 0

        self.state = np.zeros((max_size, state_dim))
        self.action = np.zeros((max_size, action_dim))
        self.next_state = np.zeros((max_size, state_dim))
        self.reward = np.zeros((max_size, 1))
        self.not_done = np.zeros((max_size, 1))

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def add(self, state, action, next_state, reward, done):
        self.state[self.ptr] = state
        self.action[self.ptr] = action
        self.next_state[self.ptr] = next_state
        self.reward[self.ptr] = reward
        self.not_done[self.ptr] = 1.0 - done

        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def sample(self, batch_size):
        ind = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.FloatTensor(self.state[ind]).to(self.device),
            torch.FloatTensor(self.action[ind]).to(self.device),
            torch.FloatTensor(self.next_state[ind]).to(self.device),
            torch.FloatTensor(self.reward[ind]).to(self.device),
            torch.FloatTensor(self.not_done[ind]).to(self.device),
        )


def compute_effective_rank(Sigma_hat):
    """Effective rank = exp(Shannon entropy of normalized eigenvalue distribution).
    Sigma_hat: [batch, d, d]
    Returns scalar (batch-averaged).
    """
    eigvals = torch.linalg.eigvalsh(Sigma_hat)  # [batch, d], ascending
    eigvals = eigvals.clamp(min=0)
    total = eigvals.sum(dim=-1, keepdim=True).clamp(min=1e-10)
    p = eigvals / total  # [batch, d]
    entropy = -(p * torch.log(p.clamp(min=1e-10))).sum(dim=-1)  # [batch]
    return torch.exp(entropy).mean().item()


def compute_pairwise_cosine(grads):
    """Mean pairwise cosine similarity across all critic pairs.
    grads: [N, batch, d]
    Returns scalar.
    """
    N = grads.shape[0]
    norms = grads.norm(dim=-1, keepdim=True).clamp(min=1e-10)  # [N, batch, 1]
    g_norm = grads / norms  # [N, batch, d]
    cos_sum = 0.0
    n_pairs = 0
    for i in range(N):
        for j in range(i + 1, N):
            cos_sum += (g_norm[i] * g_norm[j]).sum(dim=-1).mean().item()
            n_pairs += 1
    return cos_sum / n_pairs if n_pairs > 0 else 0.0
