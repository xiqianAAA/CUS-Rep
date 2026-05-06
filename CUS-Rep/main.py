import os
import sys
import argparse
import subprocess
import logging

# ==========================================
# 1. 日志配置
# ==========================================
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - [Pipeline] - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def run_command(command, stage_name):
    """
    启动独立进程执行命令，实时打印输出，并在结束后自动释放资源。
    """
    logger.info(f"{'='*20} 开始阶段: {stage_name} {'='*20}")
    logger.info(f"执行命令: {command}")
    
    try:
        # 启动子进程，stdout 和 stderr 直接重定向到当前控制台
        process = subprocess.Popen(command, shell=True, stdout=sys.stdout, stderr=sys.stderr)
        process.wait()
        
        if process.returncode != 0:
            logger.error(f"❌ {stage_name} 失败退出，退出码: {process.returncode}")
            sys.exit(process.returncode)
        else:
            logger.info(f"✅ {stage_name} 执行成功！\n")
            
    except KeyboardInterrupt:
        logger.warning(f"\n⚠️ 接收到中断信号，正在终止 {stage_name}...")
        process.terminate()
        sys.exit(1)
    except Exception as e:
        logger.error(f"❌ 运行 {stage_name} 时发生异常: {str(e)}")
        sys.exit(1)

# ==========================================
# 2. 主控流水线
# ==========================================
def main():
    parser = argparse.ArgumentParser(description="CUS-Rep 深度解耦训练全流程主控程序")
    parser.add_argument('--run_all', action='store_true', help="一键按顺序执行全流程 (数据 -> 预训练 -> 微调)")
    parser.add_argument('--stage', type=str, choices=['data', 'pretrain', 'finetune'], 
                        help="单独执行指定阶段")
    
    # 全局路径统一下发
    parser.add_argument('--data_dir', type=str, default='./dataset_pt', help="生成的图数据存放路径")
    parser.add_argument('--ckpt_dir', type=str, default='./checkpoints', help="模型权重存放路径")
    
    args = parser.parse_args()

    # 安全检查：确保所需目录存在
    os.makedirs(args.data_dir, exist_ok=True)
    os.makedirs(args.ckpt_dir, exist_ok=True)

    if not args.run_all and args.stage is None:
        logger.warning("未指定运行参数！\n示例1（一键全跑）: python main.py --run_all\n示例2（单跑数据）: python main.py --stage data")
        parser.print_help()
        sys.exit(0)

    # ---------------------------------------------------------
    # 阶段 0: 数据集构建 (Mg-Slab-11K)
    # ---------------------------------------------------------
    if args.run_all or args.stage == 'data':
        # 传入较小的 samples 数量用于快速测试，实际跑全量请去掉 --samples 10 或改大
        cmd_data = f"python build_mg_slab_dataset.py --out_dir {args.data_dir} --samples 50"
        run_command(cmd_data, "数据生成与打标 (Mg-Slab-11K)")

    # ---------------------------------------------------------
    # 阶段 1: 自监督预训练 (CUS-MAE + GSL)
    # ---------------------------------------------------------
    if args.run_all or args.stage == 'pretrain':
        # 动态传入路径与超参数
        cmd_pretrain = (
            f"python pretrain_stage1.py "
            f"--data_dir {args.data_dir} "
            f"--save_dir {args.ckpt_dir} "
            f"--epochs 100 "
            f"--batch_size 32"
        )
        run_command(cmd_pretrain, "缺陷流形自监督预训练")

    # ---------------------------------------------------------
    # 阶段 2: 大模型轻量级微调 (Graph Adapter)
    # ---------------------------------------------------------
    if args.run_all or args.stage == 'finetune':
        stage1_ckpt_path = os.path.join(args.ckpt_dir, "cus_rep_stage1_best.pth")
        
        if not os.path.exists(stage1_ckpt_path):
            logger.error(f"❌ 找不到阶段1的预训练权重: {stage1_ckpt_path}。请先执行预训练阶段！")
            sys.exit(1)
            
        cmd_finetune = (
            f"python finetune_stage2.py "
            f"--stage1_ckpt {stage1_ckpt_path} "
            f"--epochs 200 "
            f"--lr 5e-4 "
            f"--delta 1.0"
        )
        run_command(cmd_finetune, "大模型领域自适应微调")

    if args.run_all:
        logger.info("🎉 恭喜！CUS-Rep 框架两阶段解耦训练全流程已圆满跑通！")

if __name__ == "__main__":
    main()