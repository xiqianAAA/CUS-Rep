import torch
import torch.nn as nn
import torch.nn.functional as F

class GSLModule(nn.Module):
    def __init__(self, d, d_prime, d_p, tau=1.0, epsilon=0.05):
        super(GSLModule, self).__init__()
        self.tau = tau  # 温度超参数
        self.epsilon = epsilon  # 稀疏化阈值
        
        # 线性投影层[cite: 1]
        self.W_q = nn.Linear(d, d_prime, bias=False)
        self.W_k = nn.Linear(d, d_prime, bias=False)
        self.W_p = nn.Linear(d_p, d_prime, bias=False)
        
        # 注意力计算权重向量[cite: 1]
        self.a = nn.Linear(3 * d_prime, 1, bias=False)
        
        # 平衡超参数，设为可学习参数[cite: 1]
        self.lambda_param = nn.Parameter(torch.tensor(0.5))

    def forward(self, h, p, A_voro, is_training=True):
        N = h.size(0)
        
        # 计算 Query 和 Key: q_i = W_q h_i, k_j = W_k h_j[cite: 1]
        q = self.W_q(h) # [N, d_prime]
        k = self.W_k(h) # [N, d_prime]
        p_proj = self.W_p(p) # [N, N, d_prime] 假设 p 已扩展为 N x N 矩阵
        
        # 扩展 q 和 k 以进行 pairwise 拼接
        q_exp = q.unsqueeze(1).expand(N, N, -1) # [N, N, d_prime]
        k_exp = k.unsqueeze(0).expand(N, N, -1) # [N, N, d_prime]
        
        # 拼接特征: [q_i || k_j || W_p p_{ij}][cite: 1]
        cat_features = torch.cat([q_exp, k_exp, p_proj], dim=-1) # [N, N, 3*d_prime]
        
        # 计算非标准注意力得分: e_{ij} = LeakyReLU(a^T [q_i || k_j || W_p p_{ij}])[cite: 1]
        e = F.leaky_relu(self.a(cat_features).squeeze(-1)) # [N, N]
        
        # Gumbel-Sigmoid 重参数化采样[cite: 1]
        if is_training:
            # 训练阶段开启 Logistic Noise[cite: 1]
            u = torch.clamp(torch.rand_like(e), min=1e-6, max=1.0-1e-6)
            logistic_noise = torch.log(u) - torch.log(1 - u)
            A_att = torch.sigmoid((e + logistic_noise) / self.tau)
        else:
            # 推断阶段强制关闭噪声[cite: 1]
            A_att = torch.sigmoid(e / self.tau)
            
        # 残差连接与物理先验融合: A_raw = λ A_att + (1 - λ) A_voro[cite: 1]
        # 限制 lambda 在 [0,1] 区间[cite: 1]
        lamb = torch.sigmoid(self.lambda_param) 
        A_raw = lamb * A_att + (1 - lamb) * A_voro
        
        # 阈值稀疏化操作[cite: 1]
        A_final = torch.where(A_raw >= self.epsilon, A_raw, torch.zeros_like(A_raw))
        
        return A_final