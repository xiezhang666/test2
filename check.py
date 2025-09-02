import os
import json
import glob

def check_and_clean_json_files():
    """
    检查 res_part1 目录下的 JSON 文件，删除不符合要求的文件
    要求：
    1. 必须有 label 字段
    2. label 字段的值必须是 "neutral", "angry", "happy", "sad", "worried", "surprise" 中的一个
    """
    valid_labels = {"neutral", "angry", "happy", "sad", "worried", "surprise"}
    json_dir = "/mnt/public/pciego/gemini-mer/res_part1"
    
    # 获取所有 JSON 文件
    json_files = glob.glob(os.path.join(json_dir, "*.json"))
    
    deleted_files = []
    valid_files = []
    error_files = []
    
    for json_file in json_files:
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # 检查是否有 label 字段
            if 'label' not in data:
                print(f"删除文件 {json_file}: 缺少 label 字段")
                os.remove(json_file)
                deleted_files.append(json_file)
                continue
            
            # 检查 label 字段的值是否有效
            if data['label'] not in valid_labels:
                print(f"删除文件 {json_file}: label 值 '{data['label']}' 不在有效范围内")
                os.remove(json_file)
                deleted_files.append(json_file)
                continue
            
            # 文件符合要求
            valid_files.append(json_file)
            print(f"有效文件: {json_file} (label: {data['label']})")
            
        except json.JSONDecodeError:
            print(f"删除文件 {json_file}: JSON 格式错误")
            os.remove(json_file)
            deleted_files.append(json_file)
            error_files.append(json_file)
        except Exception as e:
            print(f"处理文件 {json_file} 时出错: {e}")
            error_files.append(json_file)
    
    # 输出统计信息
    print(f"\n=== 处理结果统计 ===")
    print(f"总文件数: {len(json_files)}")
    print(f"有效文件数: {len(valid_files)}")
    print(f"删除文件数: {len(deleted_files)}")
    print(f"错误文件数: {len(error_files)}")
    
    if deleted_files:
        print(f"\n删除的文件列表:")
        for file in deleted_files:
            print(f"  - {os.path.basename(file)}")

if __name__ == "__main__":
    check_and_clean_json_files() 