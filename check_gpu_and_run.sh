#!/bin/bash

# 要检查的显卡ID
GPU_ID=0
# 你的程序命令
YOUR_PROGRAM="nohup python classification.py train --dataset cad80 --dataset_path /private/szh/dataset/CAD80 --max_epochs 200 --batch_size 64 --experiment_name classification --gpus 0,"

# 循环直到显存可用
while true; do
    # 获取当前显存使用情况
    MEM_USAGE=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits --id=$GPU_ID)

    # 判断显存是否小于某个阈值（例如，1GB）
    if [ "$MEM_USAGE" -lt 3000 ]; then
        echo "显存可用，开始运行程序..."
        $YOUR_PROGRAM
        break
    fi

    echo "显存仍在使用中，等待..."
    sleep 100  # 每10秒检查一次
done
