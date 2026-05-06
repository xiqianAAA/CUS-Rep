import os
import argparse
import logging
import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# 导入拆分好的核心模块 (假设 gsl.py 和 cus_mae.py 已在同级目录)
from gsl import GSLModule
from cus_mae import CUS_MAE

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("pretrain_stage1.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class MgSlabDataset(Dataset):
    """
    镁合金表面图数据集加载器。
    实际应用中，预处理好的数据通常保存为序列化的 .pt (PyTorch Tensor) 或 .pkl 文件。
    """
    def __init__(self, data_dir):
        self.data_dir = data_dir
        # 扫描目录获取所有合法的样本文件路径
        self.file_list = [f for f in os.listdir(data_dir) if f.endswith('.pt')]
        if len(self.file_list) == 0:
            logger.warning(f"目录 {data_dir} 中未找到 .pt 文件。请确保数据已正确预处理。")

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        file_path = os.path.join(self.data_dir, self.file_list[idx])
        # 加载单张晶体图数据字典
        # 字典内应包含: 'h_0', 'p', 'A_voro', 'GCN'
        graph_data = torch.load(file_path)
        return graph_data

def collate_fn_pad(batch):
    """
    针对变长图数据的批处理函数 (Collate Function)。
    将不同原子数量的平板图进行 Padding，或组合成 Block Diagonal 形式。
    为保持 GSL 模块稠密矩阵计算的连贯性，这里采用 Padding 对齐到 Batch 内的最大原子数。
    """
    # 获取 batch 内最大的节点数 N_max
    max_nodes = max(item['h_0'].size(0) for item in batch)
    
    h_0_batch, p_batch, A_voro_batch, GCN_batch = [], [], [], []
    mask_batch = [] # 用于记录哪些节点是 padding 的真实掩码

    for item in batch:
        num_nodes = item['h_0'].size(0)
        pad_len = max_nodes - num_nodes
        
        # 对节点特征进行 0 填充
        h_pad = torch.nn.functional.pad(item['h_0'], (0, 0, 0, pad_len))
        # 对距离编码和邻接矩阵进行 2D 填充
        p_pad = torch.nn.functional.pad(item['p'], (0, 0, 0, pad_len, 0, pad_len))
        A_pad = torch.nn.functional.pad(item['A_voro'], (0, pad_len, 0, pad_len))
        # 对 GCN 进行 1D 填充 (Pad 为无穷大或特定值避免被选为掩码)
        GCN_pad = torch.nn.functional.pad(item['GCN'], (0, pad_len), value=1e4)
        
        # 记录真实节点的布尔掩码
        valid_mask = torch.cat([torch.ones(num_nodes), torch.zeros(pad_len)]).bool()
        
        h_0_batch.append(h_pad)
        p_batch.append(p_pad)
        A_voro_batch.append(A_pad)
        GCN_batch.append(GCN_pad)
        mask_batch.append(valid_mask)

    return {
        'h_0': torch.stack(h_0_batch),
        'p': torch.stack(p_batch),
        'A_voro': torch.stack(A_voro_batch),
        'GCN': torch.stack(GCN_batch),
        'valid_mask': torch.stack(mask_batch)
    }

def train_epoch(gsl_module, cus_mae_module, dataloader, optimizer, device, lambda_sparse):
    """执行单个 Epoch 的自监督预训练"""
    gsl_module.train()
    cus_mae_module.train()
    
    total_loss = 0.0
    total_recon = 0.0
    total_sparse = 0.0
    
    for batch_idx, batch_data in enumerate(dataloader):
        # 将数据迁移到指定设备 (GPU/CPU)
        h_0 = batch_data['h_0'].to(device)
        p = batch_data['p'].to(device)
        A_voro = batch_data['A_voro'].to(device)
        GCN = batch_data['GCN'].to(device)
        valid_mask = batch_data['valid_mask'].to(device) # [B, N]
        
        optimizer.zero_grad()
        
        batch_loss = 0.0
        batch_recon_loss = 0.0
        batch_sparse_loss = 0.0
        
        # 由于掩码和重构涉及复杂的图结构遍历，这里解包 Batch 进行逐图处理
        # 生产环境中可采用 PyTorch Geometric 等库进行稀疏矩阵级别的 Batch 优化
        B = h_0.size(0)
        for i in range(B):
            # 提取单张图的真实有效部分
            mask_i = valid_mask[i]
            curr_h_0 = h_0[i][mask_i]
            curr_p = p[i][mask_i][:, mask_i]
            curr_A_voro = A_voro[i][mask_i][:, mask_i]
            curr_GCN = GCN[i][mask_i]
            
            h_masked, mask_indices = cus_mae_module.biased_masking(curr_h_0, curr_GCN, mask_ratio=0.5)
            A_adj = gsl_module(h_masked, curr_p, curr_A_voro, is_training=True)
            
            h_enc = cus_mae_module.encoder(h_masked, A_adj)
            h_reconst = cus_mae_module.decoder(h_enc, mask_indices)
            
            loss_recon = cus_mae_module.scaled_cosine_error(curr_h_0[mask_indices], h_reconst)
            loss_sparse = torch.sum(torch.abs(A_adj)) / (A_adj.size(0) ** 2)
            
            loss_i = loss_recon + lambda_sparse * loss_sparse
            batch_loss += loss_i
            batch_recon_loss += loss_recon.item()
            batch_sparse_loss += loss_sparse.item()
        
        batch_loss = batch_loss / B
        batch_loss.backward()
        optimizer.step()
        
        total_loss += batch_loss.item()
        total_recon += batch_recon_loss / B
        total_sparse += batch_sparse_loss / B
        
    num_batches = len(dataloader)
    return total_loss / num_batches, total_recon / num_batches, total_sparse / num_batches

def main():
    parser = argparse.ArgumentParser(description="CUS-Rep Framework - Stage 1 Pretraining")
    parser.add_argument('--data_dir', type=str, required=True, help="预处理后 .pt 数据集所在目录")
    parser.add_argument('--save_dir', type=str, default='./checkpoints', help="模型权重保存路径")
    parser.add_argument('--epochs', type=int, default=100, help="训练轮数")
    parser.add_argument('--batch_size', type=int, default=32, help="批次大小")
    parser.add_argument('--lr', type=float, default=1e-3, help="学习率")
    parser.add_argument('--lambda_sparse', type=float, default=0.01, help="拓扑稀疏性正则化系数")
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu', help="运行设备")
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    logger.info(f"配置参数: {args}")
    device = torch.device(args.device)

    # 初始化数据集与 Dataloader
    dataset = MgSlabDataset(args.data_dir)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn_pad, drop_last=True)
    
    # 依据数据维度初始化模块 (需与预处理阶段对齐)
    feat_dim = 64
    hidden_dim = 64
    pos_dim = 16
    
    logger.info("初始化 GSL 与 CUS-MAE 模块...")
    gsl_module = GSLModule(d=feat_dim, d_prime=32, d_p=pos_dim).to(device)
    cus_mae_module = CUS_MAE(d=feat_dim, hidden_d=hidden_dim, L_enc=3).to(device)
    
    # 构建解耦训练阶段1的联合优化器[cite: 1]
    optimizer = optim.Adam([
        {'params': gsl_module.parameters(), 'lr': args.lr},
        {'params': cus_mae_module.parameters(), 'lr': args.lr}
    ], weight_decay=1e-5)

    logger.info("开始自监督预训练...")
    best_loss = float('inf')

    for epoch in range(1, args.epochs + 1):
        epoch_loss, recon_loss, sparse_loss = train_epoch(
            gsl_module, cus_mae_module, dataloader, optimizer, device, args.lambda_sparse
        )
        
        logger.info(f"Epoch [{epoch}/{args.epochs}] | "
                    f"Total Loss: {epoch_loss:.4f} | "
                    f"Recon Error: {recon_loss:.4f} | "
                    f"Sparse Penalty: {sparse_loss:.4f}")
        
        # 固化保存最佳模型权重
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            checkpoint = {
                'epoch': epoch,
                'gsl_state_dict': gsl_module.state_dict(),
                'cus_mae_state_dict': cus_mae_module.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': best_loss
            }
            save_path = os.path.join(args.save_dir, "cus_rep_stage1_best.pth")
            torch.save(checkpoint, save_path)
            logger.info(f"[*] 已将当前最佳模型参数保存至: {save_path}")

    logger.info("阶段1预训练完成。已获取高保真缺陷隐层表征提取器。")

if __name__ == "__main__":
    main()