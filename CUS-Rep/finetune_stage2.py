import os
import argparse
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import r2_score
import numpy as np

# 导入阶段1的模型 (需与前文的 gsl.py 和 cus_mae.py 保持一致)
from gsl import GSLModule
from cus_mae import CUS_MAE

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def calculate_metrics(y_true, y_pred):
    """计算下游回归任务的评价指标: MAE, RMSE, R2"""
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred)**2))
    r2 = r2_score(y_true, y_pred)
    return mae, rmse, r2

class GraphAdapter(nn.Module):
    """
    基于条件注入的轻量级图适配器模块。
    采用“降维-非线性激活-升维”瓶颈结构。
    """
    def __init__(self, d, dz, r):
        super(GraphAdapter, self).__init__()
        # mlp_down: 拼接局部特征 x 与全局条件 z_cus 后降维
        self.mlp_down = nn.Linear(d + dz, r)
        # mlp_up: 升维还原特征维度[cite: 1]
        self.mlp_up = nn.Linear(r, d)
        # 可学习标度因子 \eta，初始值设较小以保证微调初期的稳定性[cite: 1]
        self.eta = nn.Parameter(torch.tensor(0.01))

    def forward(self, x, z_cus):
        """
        x: 当前层的节点特征 [N, d]
        z_cus: 阶段1提取的全局缺陷特征 [dz]
        """
        # 将图级特征 Z_cus 广播(Broadcast)至每个节点[cite: 1]
        z_expanded = z_cus.unsqueeze(0).expand(x.size(0), -1)
        
        # 特征拼接注入: m_i = MLP_down([x_i || Z_cus])[cite: 1]
        cat_feat = torch.cat([x, z_expanded], dim=-1)
        m = self.mlp_down(cat_feat)
        
        # 激活与升维: y_i = MLP_up(GeLU(m_i))[cite: 1]
        y = self.mlp_up(F.gelu(m))
        
        # 残差连接: x_i = x_i + \eta * y_i[cite: 1]
        out = x + self.eta * y
        return out

class CUS_Rep_FinetuneModel(nn.Module):
    def __init__(self, stage1_encoder, d_model=64, dz=64, r=16, num_layers=3):
        super(CUS_Rep_FinetuneModel, self).__init__()
        # ---------------------------------------------------------
        # 模块 A: 冻结的阶段1特征提取器 (用于生成 Z_cus)
        # ---------------------------------------------------------
        self.stage1_extractor = stage1_encoder
        for param in self.stage1_extractor.parameters():
            param.requires_grad = False # 严格固化阶段1参数[cite: 1]
            
        # ---------------------------------------------------------
        # 模块 B: 模拟通用大模型基座 (M3GNet 主干)
        # 实际工程中这里应替换为 MatGL/DGL 初始化的 M3GNet 预训练模型
        # ---------------------------------------------------------
        self.m3gnet_backbone_layers = nn.ModuleList([
            nn.Linear(d_model, d_model) for _ in range(num_layers)
        ])
        for param in self.m3gnet_backbone_layers.parameters():
            param.requires_grad = False # 设置 \nabla \Theta_{M3G} = 0，防止灾难性遗忘[cite: 1]

        # ---------------------------------------------------------
        # 模块 C: 旁路插入的 Graph Adapters
        # ---------------------------------------------------------
        self.adapters = nn.ModuleList([
            GraphAdapter(d=d_model, dz=dz, r=r) for _ in range(num_layers)
        ])
        
        # ---------------------------------------------------------
        # 模块 D: 全局池化与回归多层感知机 (MLP)
        # ---------------------------------------------------------
        self.readout_mlp = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1) # 输出最终表面缺陷形成能标量 \gamma[cite: 1]
        )

    def forward(self, h_0, A_adj):
        """
        注意：阶段2输入为无掩码(Unmasked)的全量晶体图数据[cite: 1]。
        """
        # 1. 提取 Z_cus 先验 (无梯度)[cite: 1]
        with torch.no_grad():
            h_stage1 = self.stage1_extractor.encoder(h_0, A_adj)
            z_cus = torch.mean(h_stage1, dim=0) # [dz]

        # 2. 注入特征流与前向传递
        x = h_0
        for i in range(len(self.m3gnet_backbone_layers)):
            # 大模型冻结层前向推断 (此处为占位演示)
            x_m3g = F.relu(self.m3gnet_backbone_layers[i](x))
            
            # 适配器旁路自适应补偿与融合[cite: 1]
            x = self.adapters[i](x_m3g, z_cus)
            
        # 3. 全局池化 (Graph-level Representation)[cite: 1]
        graph_embed = torch.mean(x, dim=0, keepdim=True) # [1, d_model]
        
        # 4. 回归头输出预测能量 \hat{\gamma}[cite: 1]
        gamma_pred = self.readout_mlp(graph_embed).squeeze()
        return gamma_pred

def collate_fn_stage2(batch):
    """
    由于阶段2收敛于宏观图级且计算依赖全局池化，
    为了精确处理每一张图的图级标签，采用列表存储或 PyG 的 Batch 模式。
    此处采用轻量列表返回以适应单图遍历逻辑。
    """
    return batch

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage1_ckpt', type=str, required=True, help="阶段1训练好的最佳模型权重路径")
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--lr', type=float, default=5e-4, help="Adapter 的学习率")
    parser.add_argument('--delta', type=float, default=1.0, help="Huber Loss 的平滑阈值超参数")
    args = parser.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    logger.info("构建并加载阶段1预训练 CUS-MAE 模块...")
    stage1_model = CUS_MAE(d=64, hidden_d=64, L_enc=3)
    checkpoint = torch.load(args.stage1_ckpt, map_location='cpu')
    stage1_model.load_state_dict(checkpoint['cus_mae_state_dict'])
    stage1_model.eval() # 固化编码器参数[cite: 1]

    logger.info("初始化 CUS-Rep 阶段2大模型适配器...")
    model = CUS_Rep_FinetuneModel(stage1_encoder=stage1_model, d_model=64, dz=64, r=16).to(device)

    # 统计可训练参数比例，验证“小于1%”的特性[cite: 1]
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    logger.info(f"可训练参数(Adapter+MLP): {trainable_params} | 冻结参数: {frozen_params}")

    # 定义平滑 L1 损失 (Huber Loss)[cite: 1]
    criterion = nn.HuberLoss(delta=args.delta)
    
    # 仅将 requires_grad=True 的参数传入优化器，彻底阻断灾难性遗忘[cite: 1]
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=1e-4)

    # (伪代码) Dataloader 初始化
    # dataset = MgSlabDatasetStage2(data_dir='./data')
    # dataloader = DataLoader(dataset, batch_size=32, collate_fn=collate_fn_stage2)
    
    # --- 为保证运行，使用随机生成的伪 Batch 数据进行流程跑通演示 ---
    dummy_batch = [{'h_0': torch.randn(50, 64), 'A_adj': torch.rand(50, 50), 'energy': torch.tensor(1.25)} for _ in range(32)]
    dataloader = [dummy_batch] * 10 # 伪造10个batch
    
    best_rmse = float('inf')

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        all_preds, all_truths = [], []
        
        for batch in dataloader:
            optimizer.zero_grad()
            batch_loss = 0.0
            
            for graph in batch:
                h_0 = graph['h_0'].to(device)
                A_adj = graph['A_adj'].to(device) # 推断阶段直接使用确定的物理邻接或 GSL 生成的确切概率矩阵
                y_true = graph['energy'].to(device)
                
                # 前向推断输出标量 \gamma
                y_pred = model(h_0, A_adj)
                
                loss = criterion(y_pred, y_true)
                batch_loss += loss
                
                all_preds.append(y_pred.item())
                all_truths.append(y_true.item())
                
            # 梯度反向传播
            batch_loss = batch_loss / len(batch)
            batch_loss.backward()
            optimizer.step()
            
            epoch_loss += batch_loss.item()
            
        # 计算全局指标
        mae, rmse, r2 = calculate_metrics(all_truths, all_preds)
        
        if epoch % 10 == 0 or epoch == 1:
            logger.info(f"Epoch {epoch:03d} | Loss: {epoch_loss/len(dataloader):.4f} | MAE: {mae:.4f} | RMSE: {rmse:.4f} | R2: {r2:.4f}")
            
        # 记录最优模型 (基于长尾泛化核心指标 RMSE)[cite: 1]
        if rmse < best_rmse:
            best_rmse = rmse
            # torch.save(model.state_dict(), "cus_rep_stage2_best.pth")

if __name__ == "__main__":
    # 模拟命令行参数执行
    # python finetune_stage2.py --stage1_ckpt checkpoints/cus_rep_stage1_best.pth
    pass