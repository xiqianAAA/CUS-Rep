import os
import argparse
import random
import numpy as np
import torch
from scipy.stats import qmc
from pymatgen.core import Structure
from pymatgen.core.surface import generate_all_slabs
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from pymatgen.analysis.local_env import VoronoiNN
from chgnet.model.dynamics import StructOptimizer

# ==========================================
# 1. 基准结构池与平板切分
# ==========================================
def get_multi_source_bulk_structures():
    """
    模拟从多源数据库汇聚 132 个初始构型。
    实际工程中这里将调用 MPRester (Materials Project), OQMD API 等获取数据。
    此处返回一个包含高保真 hcp 纯镁基胞的列表作为系统演示。
    """
    mg_lattice = [[3.19, 0, 0], [-1.595, 2.76, 0], [0, 0, 5.18]]
    mg_bulk = Structure(mg_lattice, ["Mg", "Mg"], [[0.333, 0.667, 0.25], [0.667, 0.333, 0.75]])
    # 模拟返回 132 个基态纯相与固溶体结构
    return [mg_bulk] * 132 

def cleave_and_constrain_slabs(bulk_structures, max_index=3, min_slab=15.0, min_vac=20.0):
    """切分平板并设置中心体相原子固定约束"""
    constrained_slabs = []
    for bulk in bulk_structures:
        sga = SpacegroupAnalyzer(bulk)
        std_bulk = sga.get_conventional_standard_structure()
        
        # 遍历最大米勒指数 <= 3 的晶向
        slabs = generate_all_slabs(std_bulk, max_index, min_slab, min_vac, center_slab=True)
        
        for slab in slabs:
            # 2x2 或 3x3 超胞扩充
            slab.make_supercell([2, 2, 1])
            
            # 为模拟体相约束，固定平板中心区域的体相原子
            z_coords = [site.coords[2] for site in slab]
            z_min, z_max = min(z_coords), max(z_coords)
            
            selective_dynamics = []
            for site in slab:
                z = site.coords[2]
                # 判断是否处于最外侧的3个活性原子层 (近似设定为距离表面 3.0 Å 内)
                if z <= z_min + 3.0 or z >= z_max - 3.0:
                    selective_dynamics.append([True, True, True])   # 表面原子允许弛豫
                else:
                    selective_dynamics.append([False, False, False])# 冻结中心体相原子
            
            slab.add_site_property("selective_dynamics", selective_dynamics)
            constrained_slabs.append(slab)
            
    print(f"[*] 成功生成包含中心约束的基准平板：{len(constrained_slabs)} 种")
    return constrained_slabs

# ==========================================
# 2. LHS 受控微观缺陷演化
# ==========================================
def symmetric_lhs_defect_engineering(pure_slabs, num_samples=35000):
    """基于 LHS 策略对称地执行空位、置换与吸附原子演化"""
    dopants = ['Al', 'Zn', 'Y', 'Gd', 'Nd'] 
    defective_structures = []
    
    # LHS 将多维缺陷参数空间划分为等概率超立方体网格
    sampler = qmc.LatinHypercube(d=4) 
    sample_points = sampler.random(n=num_samples)
    
    for i in range(num_samples):
        slab = random.choice(pure_slabs).copy()
        
        # 分离出上下表面（处于 selective_dynamics 为 True 的原子）
        top_indices = [j for j, sd in enumerate(slab.site_properties["selective_dynamics"]) if sd[0] and slab[j].coords[2] > slab.center_of_mass[2]]
        bottom_indices = [j for j, sd in enumerate(slab.site_properties["selective_dynamics"]) if sd[0] and slab[j].coords[2] < slab.center_of_mass[2]]
        
        # LHS 决定缺陷比例
        vac_ratio = sample_points[i][0] * 0.15 
        dop_ratio = sample_points[i][1] * 0.15 
        adatom_ratio = sample_points[i][2] * 0.05 
        dop_elem = dopants[int(sample_points[i][3] * len(dopants))]
        
        # 保证对称演化
        num_vac = int(min(len(top_indices), len(bottom_indices)) * vac_ratio)
        num_dop = int(min(len(top_indices), len(bottom_indices)) * dop_ratio)
        num_ada = int(min(len(top_indices), len(bottom_indices)) * adatom_ratio)
        
        random.shuffle(top_indices)
        random.shuffle(bottom_indices)
        
        # 1. 引入置换替换 (对称替换)
        for j in range(num_dop):
            slab.replace(top_indices[j], dop_elem)
            slab.replace(bottom_indices[j], dop_elem)
            
        # 2. 引入吸附原子 (对称添加)
        for j in range(num_ada):
            top_site = slab[top_indices[j+num_dop]].coords
            bottom_site = slab[bottom_indices[j+num_dop]].coords
            slab.append(dop_elem, top_site + [0, 0, 1.5], coords_are_cartesian=True)
            slab.append(dop_elem, bottom_site - [0, 0, 1.5], coords_are_cartesian=True)
            
        # 3. 引入空位剥离 (倒序删除防止索引越界)
        vac_to_remove = sorted(top_indices[-num_vac:] + bottom_indices[-num_vac:], reverse=True)
        for j in vac_to_remove:
            slab.remove_sites([j])
            
        defective_structures.append(slab)
        
    print(f"[*] LHS 抽样完成，生成缺陷候选构型：{len(defective_structures)} 个")
    return defective_structures

# ==========================================
# 3. 结构弛豫与高精度打标
# ==========================================
def filter_collision(structure, threshold=1.8):
    """剔除原子距离小于 1.8 Å 的非物理重叠构型"""
    distance_matrix = structure.distance_matrix
    np.fill_diagonal(distance_matrix, np.inf)
    if np.min(distance_matrix) < threshold:
        return False
    return True

def relax_and_label_structures(defective_structures, chemical_potentials):
    """使用 CHGNet 弛豫结构，并计算缺陷表面形成能"""
    optimizer = StructOptimizer() # CHGNet 结构优化器
    valid_dataset = []
    
    for i, struct in enumerate(defective_structures):
        if not filter_collision(struct):
            continue
            
        try:
            # 弛豫：设置最大受力 0.05 eV/Å
            result = optimizer.relax(struct, fmax=0.05, steps=200, verbose=False)
            relaxed_struct = result['final_structure']
            e_slab = result['trajectory'].energies[-1] 
        except Exception as e:
            continue
            
        # 计算广义表面缺陷形成能 γ
        comp = relaxed_struct.composition
        n_mg = comp.get('Mg', 0)
        
        sum_mu_dopants = sum([comp.get(elem, 0) * chemical_potentials.get(elem, 0) 
                              for elem in comp.elements if elem.symbol != 'Mg'])
        
        # 计算晶胞单侧表面积 A
        matrix = relaxed_struct.lattice.matrix
        area = np.linalg.norm(np.cross(matrix[0], matrix[1]))
        
        gamma = (1.0 / (2.0 * area)) * (e_slab - n_mg * chemical_potentials['Mg'] - sum_mu_dopants)
        
        valid_dataset.append({
            'structure': relaxed_struct,
            'energy': e_slab,
            'gamma': gamma
        })
        
    print(f"[*] 弛豫完成，有效收敛的物理合法平板数量：{len(valid_dataset)}")
    return valid_dataset

# ==========================================
# 4. 图表征与物理拓扑先验提取
# ==========================================
def extract_graph_and_gcn(valid_dataset):
    """基于 4.0 Å 截断提取 Voronoi 邻接矩阵与长尾广义配位数(GCN)"""
    vnn = VoronoiNN(cutoff=4.0, compute_adj_neighbors=True) 
    
    for data in valid_dataset:
        struct = data['structure']
        num_atoms = len(struct)
        A_voro = np.zeros((num_atoms, num_atoms))
        cn_list = np.zeros(num_atoms)
        
        # 获取第一近邻与常规配位数
        for i in range(num_atoms):
            try:
                neighbors = vnn.get_nn_info(struct, i)
                cn_list[i] = len(neighbors)
                for nn in neighbors:
                    j = nn['site_index']
                    A_voro[i, j] = 1.0 
            except Exception:
                # 容错处理：若该原子完全孤立
                cn_list[i] = 0.0
                
        # 计算广义配位数 GCN
        cn_max = 12.0 
        gcn_list = np.zeros(num_atoms)
        
        for i in range(num_atoms):
            neighbors = np.where(A_voro[i] == 1.0)[0]
            if len(neighbors) > 0:
                gcn_list[i] = np.sum(cn_list[neighbors]) / cn_max
            else:
                gcn_list[i] = 0.0
                
        data['A_voro'] = A_voro
        data['GCN'] = gcn_list

    print(f"[*] 图表征提取完成，已获取 {len(valid_dataset)} 组局部拓扑特征")
    return valid_dataset

# ==========================================
# 5. 主程序入口与本地序列化落地
# ==========================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="生成面向 CUS 的 Mg-Slab-11K 图数据集")
    parser.add_argument('--out_dir', type=str, default='./dataset_pt', help="序列化图数据的保存目录")
    parser.add_argument('--samples', type=int, default=10, help="LHS 缺陷候选构型抽样数量 (测试环境建议设小，如10)")
    args = parser.parse_args()

    # 建立存储文件夹
    os.makedirs(args.out_dir, exist_ok=True)
    
    # [Step 1] 构建多源结构池与基准平板
    bulk_structures = get_multi_source_bulk_structures()
    pure_slabs = cleave_and_constrain_slabs(bulk_structures, max_index=1) # 测试环境建议调低 max_index 以加速
    
    # [Step 2] 拉丁超立方缺陷演化
    defective_structures = symmetric_lhs_defect_engineering(pure_slabs, num_samples=args.samples)
    
    # [Step 3] CHGNet 结构弛豫与能量打标
    # 模拟稳态块体基态化学势 (仅供流程测试，实际需依据严格 DFT 标定)
    chem_pots = {'Mg': -1.53, 'Al': -3.20, 'Zn': -1.10, 'Y': -6.50, 'Gd': -4.50, 'Nd': -5.10} 
    valid_dataset = relax_and_label_structures(defective_structures, chem_pots)
    
    if len(valid_dataset) == 0:
        print("[-] 警告: 弛豫后未获得有效结构，请增加 --samples 抽样数量。")
        exit(0)
    
    # [Step 4] 图拓扑特征提取
    final_dataset = extract_graph_and_gcn(valid_dataset)
    
    # [Step 5] 数据张量化与本地落地存储
    print(f"[*] 正在将图数据张量化并序列化保存至: {args.out_dir}")
    for idx, data in enumerate(final_dataset):
        num_atoms = len(data['structure'])
        
        # 将拓扑与属性特征转化为 PyTorch 张量
        # 注: 在实际的材料信息学管道中，h_0 会用原子序数、电负性等映射，此处以高斯随机数占位以跑通流程
        # p 会通过高斯展开生成，此处同样以占位符表示空间距离编码
        graph_dict = {
            'h_0': torch.randn(num_atoms, 64), 
            'p': torch.randn(num_atoms, num_atoms, 16), 
            'A_voro': torch.tensor(data['A_voro'], dtype=torch.float32),
            'GCN': torch.tensor(data['GCN'], dtype=torch.float32),
            'energy': torch.tensor(data['gamma'], dtype=torch.float32)
        }
        
        # 以独立的 .pt 文件保存，适配 PyTorch 的 Dataset 读取范式
        save_path = os.path.join(args.out_dir, f"graph_{idx:05d}.pt")
        torch.save(graph_dict, save_path)
        
    print("\n✅ Mg-Slab-11K 数据生成与序列化管道已全流程完成！")