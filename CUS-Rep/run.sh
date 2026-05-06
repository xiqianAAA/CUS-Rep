#!/bin/bash
# CUS-Rep 快捷启动脚本

echo "=== 开始配置 CUS-Rep 环境 ==="
# 如果有虚拟环境，可以在这里激活，例如：
# source activate cus_rep_env

echo "=== 启动主控程序 ==="
# 启动全量任务并将日志输出到文件，同时在后台运行防断网
nohup python main.py --run_all > pipeline_run.log 2>&1 &

echo "任务已提交至后台！你可以使用 'tail -f pipeline_run.log' 查看实时进度。"