#!/bin/bash

# 视频情绪分析处理管道脚本
# 功能：循环执行 main.py 和 check.py，直到达到最大循环次数

# 配置参数
MAX_LOOPS=50  # 最大循环次
CURRENT_LOOP=1

# 脚本参数（可通过命令行传递）
CSV_FILE="${1:-subset.csv}" 
VIDEO_DIR="${2:-/mnt/public/xuezy/clip_face/extracted_faces_20250819_181153/}"
PROMPT_FILE="${3:-/mnt/public/pciego/gxj/test_gemma/prompts/prompt.txt}"
OUTPUT_DIR="${4:-res_test}"
MAX_PROCESS="${5:-3}"
WAIT_TIME="${6:-30}"

echo "=========================================="
echo "视频情绪分析处理管道启动"
echo "=========================================="
echo "CSV文件: $CSV_FILE"
echo "视频目录: $VIDEO_DIR"
echo "提示词文件: $PROMPT_FILE"
echo "输出目录: $OUTPUT_DIR"
echo "最大线程数: $MAX_PROCESS"
echo "等待时间: $WAIT_TIME 秒"
echo "最大循环次数: $MAX_LOOPS"
echo "=========================================="

# 检查必要文件是否存在
if [ ! -f "main.py" ]; then
    echo "错误: 找不到 main.py 文件"
    exit 1
fi

if [ ! -f "check.py" ]; then
    echo "错误: 找不到 check.py 文件"
    exit 1
fi

if [ ! -f "$CSV_FILE" ]; then
    echo "错误: 找不到 CSV 文件: $CSV_FILE"
    exit 1
fi

if [ ! -f "$PROMPT_FILE" ]; then
    echo "错误: 找不到提示词文件: $PROMPT_FILE"
    exit 1
fi

# 创建输出目录
mkdir -p "$OUTPUT_DIR"

# 记录开始时间
START_TIME=$(date)
echo "开始时间: $START_TIME"
echo ""

# 主循环
while [ $CURRENT_LOOP -le $MAX_LOOPS ]; do
    echo "=========================================="
    echo "第 $CURRENT_LOOP / $MAX_LOOPS 轮处理开始"
    echo "开始时间: $(date)"
    echo "=========================================="
    
    # 执行 main.py
    echo ">>> 正在执行视频情绪分析 (main.py)..."
    python main.py \
        --csv_file "$CSV_FILE" \
        --video_dir "$VIDEO_DIR" \
        --prompt_file "$PROMPT_FILE" \
        --output_dir "$OUTPUT_DIR" \
        --max_process "$MAX_PROCESS" \
        --wait_time "$WAIT_TIME"
    
    # 检查 main.py 执行状态
    if [ $? -eq 0 ]; then
        echo ">>> main.py 执行成功"
    else
        echo ">>> main.py 执行失败，退出码: $?"
        echo ">>> 继续执行清理步骤..."
    fi
    
    echo ""
    echo ">>> 正在执行文件检查和清理 (check.py)..."
    
    # 执行 check.py
    python check.py
    
    # 检查 check.py 执行状态
    if [ $? -eq 0 ]; then
        echo ">>> check.py 执行成功"
    else
        echo ">>> check.py 执行失败，退出码: $?"
    fi
    
    echo ""
    echo "=========================================="
    echo "第 $CURRENT_LOOP 轮处理完成"
    echo "完成时间: $(date)"
    
    # 统计当前有效文件数量
    if [ -d "$OUTPUT_DIR" ]; then
        VALID_FILES=$(find "$OUTPUT_DIR" -name "*.json" | wc -l)
        echo "当前有效JSON文件数量: $VALID_FILES"
    fi
    
    echo "=========================================="
    echo ""
    
    # 递增循环计数器
    CURRENT_LOOP=$((CURRENT_LOOP + 1))
    
    # 如果不是最后一轮，添加间隔时间
    if [ $CURRENT_LOOP -le $MAX_LOOPS ]; then
        echo "等待 10 秒后开始下一轮..."
        sleep 10
        echo ""
    fi
done

# 记录结束时间和统计信息
END_TIME=$(date)
echo "=========================================="
echo "所有处理循环完成！"
echo "=========================================="
echo "开始时间: $START_TIME"
echo "结束时间: $END_TIME"

if [ -d "$OUTPUT_DIR" ]; then
    FINAL_FILES=$(find "$OUTPUT_DIR" -name "*.json" | wc -l)
    echo "最终有效JSON文件数量: $FINAL_FILES"
fi

echo "总共执行了 $MAX_LOOPS 轮处理循环"
echo "处理管道执行完毕！"
echo "==========================================" 