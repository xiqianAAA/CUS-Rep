class CUS_MAE(nn.Module):
    def __init__(self, d, hidden_d, L_enc, gamma=1.0, beta=2.0):
        super(CUS_MAE, self).__init__()
        self.gamma = gamma  # 控制偏置程度的超参数[cite: 1]
        self.beta = beta    # 缩放余弦误差的缩放因子[cite: 1]
        self.L_enc = L_enc  # 编码器层数[cite: 1]
        
        # [MASK] 标记，共享的可学习特征向量[cite: 1]
        self.mask_token = nn.Parameter(torch.zeros(d))
        nn.init.xavier_normal_(self.mask_token.unsqueeze(0))
        
        # 编码器参数：为每一层定义 W_enc 和 W_msg[cite: 1]
        self.W_enc_list = nn.ModuleList([nn.Linear(d if l==0 else hidden_d, hidden_d) for l in range(L_enc)])
        self.W_msg_list = nn.ModuleList([nn.Linear(d if l==0 else hidden_d, hidden_d) for l in range(L_enc)])
        
        # 解码器参数：浅层多层感知机 (MLP)[cite: 1]
        self.W_proj = nn.Linear(hidden_d, hidden_d)
        self.W_dec = nn.Linear(hidden_d, d)

    def biased_masking(self, h_0, GCN, mask_ratio=0.5):
        """基于 GCN 偏置的掩码策略[cite: 1]"""
        N = h_0.size(0)
        num_mask = max(1, int(N * mask_ratio))
        
        # 计算掩码概率: p_i \propto \exp(-\gamma \text{GCN}_i)[cite: 1]
        probs = torch.exp(-self.gamma * GCN)
        probs = probs / probs.sum()
        
        # 根据概率无放回采样掩码节点[cite: 1]
        mask_indices = torch.multinomial(probs, num_mask, replacement=False)
        
        # 替换特征为 [MASK] 标记[cite: 1]
        h_masked = h_0.clone()
        h_masked[mask_indices] = self.mask_token
        
        return h_masked, mask_indices

    def encoder(self, h_masked, A_adj):
        """图编码器消息传递[cite: 1]"""
        h = h_masked
        for l in range(self.L_enc):
            # h_i^{(l+1)} = ELU( W_enc * h_i + \sum \alpha_{ij} * W_msg * h_j )[cite: 1]
            h_self = self.W_enc_list[l](h)
            h_neigh = torch.matmul(A_adj, self.W_msg_list[l](h))
            h = F.elu(h_self + h_neigh)
        return h

    def decoder(self, h_enc, mask_indices):
        """浅层多层感知机解码器[cite: 1]"""
        h_mask_enc = h_enc[mask_indices]
        # \hat{h}_i = W_dec ReLU(W_proj h_i^{(L_enc)})[cite: 1]
        h_reconst = self.W_dec(F.relu(self.W_proj(h_mask_enc)))
        return h_reconst

    def scaled_cosine_error(self, h_0_masked, h_reconst):
        """重建损失：缩放余弦误差 (SCE)[cite: 1]"""
        # 计算余弦相似度
        cos_sim = F.cosine_similarity(h_0_masked, h_reconst, dim=-1)
        # 缩放余弦误差公式[cite: 1]
        loss_recon = torch.mean(torch.pow(1 - cos_sim, self.beta))
        return loss_recon

    def forward(self, h_0, A_adj, GCN, mask_ratio=0.5):
        # 1. 偏置掩码[cite: 1]
        h_masked, mask_indices = self.biased_masking(h_0, GCN, mask_ratio)
        
        # 2. 编码器提取特征[cite: 1]
        h_enc = self.encoder(h_masked, A_adj)
        
        # 3. 全局池化得到缺陷表征 Z_cus (简单以均值池化为例)[cite: 1]
        Z_cus = torch.mean(h_enc, dim=0) 
        
        # 4. 解码重构掩码节点[cite: 1]
        h_reconst = self.decoder(h_enc, mask_indices)
        
        # 5. 计算损失[cite: 1]
        loss_recon = self.scaled_cosine_error(h_0[mask_indices], h_reconst)
        
        return Z_cus, loss_recon