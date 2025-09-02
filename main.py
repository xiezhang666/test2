import argparse
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import json_repair
import numpy as np
import pandas as pd

from gemma_api import GoogleGenAIUploader


def process_video_emotion(video_paths, api_key, prompt):
    """
    处理视频并分析情绪

    参数:
        video_path: 视频文件路径
        api_key: Google Gemini API密钥
        prompt: 情绪分析提示词

    返回:
        情绪分析结果
    """

    # 初始化上传器并处理视频
    uploader = GoogleGenAIUploader(api_key=api_key, prompt=prompt)
    results = uploader.process_files(video_paths)

    file_path, response = results[0]  # 获取处理结果
    print(response)

    # 查找并提取JSON部分
    json_start = response.find("{")
    json_end = response.rfind("}") + 1

    if json_start >= 0 and json_end > json_start:
        json_str = response[json_start:json_end]
        try:
            result = json_repair.loads(json_str)
            return result
        except Exception as e:
            print(f"JSON解析错误: {e}")
            print(f"原始响应: {response}")
            return None
    else:
        print(f"未找到有效的JSON格式: {response}")
        return None


def find_video_file(folder_path):
    """
    查找视频文件，支持mp4和avi格式

    参数:
        video_name: 视频名称（不含扩展名）
        video_dir: 视频目录

    返回:
        完整的视频文件路径，如果找不到返回None
    """
    if not os.path.isdir(folder_path):
        print(f"错误：文件夹路径不存在或不是一个目录: {folder_path}")
        return []

    image_files = []
    for filename in os.listdir(folder_path):
        # 检查文件是否是 .jpg 格式且符合命名模式
        if filename.lower().startswith("clip_") and filename.lower().endswith(".jpg"):
            try:
                # 提取最后一个下划线后的数字作为排序键
                # 例如 'clip_999_15.jpg' -> '15.jpg' -> '15'
                parts = filename.rsplit("_", 1)  # 从右边开始分割一次
                if len(parts) > 1:
                    number_str_with_ext = parts[1]
                    number_str = number_str_with_ext.split(".")[0]  # 移除扩展名
                    sort_key = int(number_str)
                    image_files.append((filename, sort_key))
            except ValueError:
                # 如果转换失败（例如文件名不符合预期），则跳过
                continue
            except IndexError:
                # 如果没有下划线分隔符，也会跳过
                continue

    # 根据 sort_key (数字) 进行排序
    # lambda x: x[1] 表示使用元组的第二个元素（即 sort_key）进行排序
    image_files.sort(key=lambda x: x[1])

    # 提取排序后的文件名
    sorted_filenames = [item[0] for item in image_files]

    result = []
    for fname in sorted_filenames:
        result.append(os.path.join(folder_path, fname))
    return result


def process_single_video(
    video_name, prompt, api_key, video_dir, output_dir, sleep_time=0.1
):
    """
    处理单个视频

    参数:
        video_name: 视频名称
        prompt: 情绪分析提示词
        api_key: API密钥
        video_dir: 视频目录
        output_dir: 输出目录
        sleep_time: 延迟时间
    """
    time.sleep(sleep_time)

    # 查找视频文件
    video_path = find_video_file(os.path.join(video_dir, video_name))
    if not video_path:
        print(f"数据不存在: {video_name} ")
        return

    output_file = os.path.join(output_dir, f"{video_name}.json")

    # 跳过已处理的文件
    if os.path.exists(output_file):
        print(f"跳过已处理: {video_name}")
        return

    try:
        # 处理视频情绪分析
        result = process_video_emotion(video_path, api_key, prompt)

        if result:
            # 保存结果到文件
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
            print(f"已处理: {video_name}, 情绪: {result.get('label', 'unknown')}")
        else:
            print(f"处理失败: {video_name} - 未获得有效结果")

    except Exception as e:
        print(f"处理出错 [{api_key[:20]}...] - {video_name}: {e}")

    return


def load_prompt_from_file(prompt_file):
    """从文件加载prompt"""
    try:
        with open(prompt_file, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        print(f"错误：找不到prompt文件 {prompt_file}")
        return None
    except Exception as e:
        print(f"读取prompt文件时出错: {e}")
        return None


def batch_process_emotions(
    csv_file, video_dir, api_keys, prompt_file, output_dir, max_process, wait_time
):
    """
    批量处理视频情绪分析

    参数:
        csv_file: CSV文件路径，包含video name列表
        video_dir: 视频目录
        api_keys: API密钥列表
        prompt_file: prompt文件路径
        output_dir: 输出目录
        max_process: 最大进程数
        wait_time: 等待时间
    """

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 加载prompt
    prompt = load_prompt_from_file(prompt_file)
    if prompt is None:
        return

    # 读取CSV文件
    try:
        df = pd.read_csv(csv_file)
        video_names = df["name"].tolist()
    except Exception as e:
        print(f"读取CSV文件出错: {e}")
        return

    # 分配API密钥
    num_keys = len(api_keys)

    # 生成输入参数表
    args_list = []
    cnt = 0
    cnt_processed = 0

    for video_name in video_names:
        api_key = api_keys[cnt % num_keys]

        # 检查是否已处理
        output_file = os.path.join(output_dir, f"{video_name}.json")
        if os.path.exists(output_file):
            cnt_processed += 1
            continue

        args_list.append((video_name, prompt, api_key, video_dir, output_dir))
        cnt += 1

    num_all_samples = len(args_list)
    max_process = min(max_process, num_keys)

    print("\n\n========== {} 个视频已处理。".format(cnt_processed))
    print("========== {} 个视频需要处理。\n".format(num_all_samples))
    print(
        "========== {} 个API密钥，max_workers={}，平均每个密钥处理 {} 个请求。\n".format(
            len(api_keys), max_process, num_all_samples // len(api_keys)
        )
    )

    # 分批处理
    args_start_idx = 0
    while args_start_idx < len(args_list):
        args_end_idx = args_start_idx + max_process
        args_end_idx = min(args_end_idx, len(args_list))
        args_subset = args_list[args_start_idx:args_end_idx]

        t1 = time.time()

        # 创建线程池
        max_process_current = min(len(args_subset), max_process)

        # 使用ThreadPoolExecutor进行多线程处理
        with ThreadPoolExecutor(max_workers=max_process_current) as executor:
            futures = []
            prompt_idx = 1

            for args in args_subset:
                video_name, prompt, api_key, video_dir, output_dir = args
                sleep_time = prompt_idx - 1

                futures.append(
                    executor.submit(
                        process_single_video,
                        video_name,
                        prompt,
                        api_key,
                        video_dir,
                        output_dir,
                        sleep_time,
                    )
                )

                prompt_idx += 1
                if prompt_idx > max_process_current:
                    prompt_idx = 1

            # 等待所有任务完成
            for future in as_completed(futures):
                future.result()

        t2 = time.time()
        t = t2 - t1
        if t < wait_time:
            time.sleep(wait_time - t)
        time.sleep(0.5)

        t3 = time.time()
        args_start_idx = args_end_idx

        print(
            "======== 批次完成: {} 个视频，耗时 {:.1f} 秒".format(
                len(args_subset), t3 - t1
            )
        )
        num_remain_samples = num_all_samples + 1 - args_start_idx
        print(
            "======== {} 个视频未处理，预计还需 {:.1f} 小时。\n".format(
                num_remain_samples,
                np.ceil(num_remain_samples / max_process_current) * (t3 - t1) / 3600,
            )
        )


def main():
    parser = argparse.ArgumentParser(description="使用Gemini批量处理视频情绪分析")
    parser.add_argument(
        "--csv_file",
        default="subset.csv",
        help="包含视频名称的CSV文件路径",
    )
    parser.add_argument(
        "--video_dir",
        default="/mnt/public/xuezy/clip_face/extracted_faces_20250819_181153/",
        help="视频目录",
    )
    parser.add_argument(
        "--prompt_file", default="./prompts/prompt.txt", help="情绪分析prompt文件路径"
    )
    parser.add_argument("--output_dir", default="./res", help="结果保存目录")
    parser.add_argument("--max_process", type=int, default=5, help="最大线程数")
    parser.add_argument(
        "--wait_time", type=int, default=30, help="每批次的最小时间间隔（秒）"
    )

    args = parser.parse_args()

    # API密钥列表
    api_keys = [
        "AIzaSyCOjR5JTBcQ6EHIMjs4rwJi2mlh8Gf--dc",
        "AIzaSyBfcPAkQEedlYGCOUcrsz4K-SSNW8n6IqA",
        "AIzaSyBrrwtfSzZOy9ZcuZs0EUN_nGepcSnQ-2I",
        "AIzaSyAlvXucbXgVUQYJDAq3DrjFyjjnYxq1eWk",
        "AIzaSyADIsLnA4a-P7wJZhYcYarfXS4NNf347Kw",
        "AIzaSyDop__RFiPY8cLZtGVtsMoMRa3PoPyHG0I",
        "AIzaSyC69A30ZRk0YXeZe35nCVT2dyiyvZhdXBE",
        "AIzaSyBaI9gf2ROi9oZjkVh9muXG06ULY0xSjmI",
        "AIzaSyBgSrYFLOvxWKmpzPVAvfaC_sFYdfrL6Xg",
        "AIzaSyDZmHyZt45x0r1nG_MJcNF6H7-Oy9TzLvo",
        "AIzaSyBvqX6ofmK519dj-ZFw4IG5vZpUzaDyVSE",
        "AIzaSyDeKe3h5cUH-GcPC9YnVprgC80rboeWZao",
        "AIzaSyA1Irf74OPwUmVkQyeXz6p6zaarKx3DpbY",
        "AIzaSyB-XAd9lGHCWNLHZrJEmrTvApnd2Op9owk",
        "AIzaSyC5bI-AJmd-yLmEwHUe-HIrxFWpn7r1Wis",
        "AIzaSyBJ7nXW2IezIg6C20SXHdrb1MQDWx7N1JM",
        "AIzaSyDudre5GFh7kTmuyBePIpq7c8oNzVcRJjg",
        "AIzaSyA_botCsASIAUfRODEiFjKDRSpHFynDMKc",
        "AIzaSyDo2eZn4pMiw5nya0iil0WUsEgVJl5AgzU",
        "AIzaSyAJqeULBmm5QYmRsZvoZHfdfUomXrxLLdE",
        "AIzaSyCtpmbipGkUkZClFXg_gqSxIdI1Lzp7fr4",
        "AIzaSyCbdhnRfaGk9r6QUAZCddX3fQ852HxHdnM",
        "AIzaSyBdtXwkTjNISPNPnD7hf78mPzymQlKhGdE",
        "AIzaSyB_cDzxgzxjXM4lkd9fJ2zmXDsoGvX8KVg",
        "AIzaSyDBuxWY-HymSFCzbuY_YaJja_b_ZLNafFc",
    ]

    # 每次随机采样5个key
    api_keys = random.sample(api_keys, args.max_process * 3)

    # 开始批量处理
    batch_process_emotions(
        args.csv_file,
        args.video_dir,
        api_keys,
        args.prompt_file,
        args.output_dir,
        args.max_process,
        args.wait_time,
    )


if __name__ == "__main__":
    main()
