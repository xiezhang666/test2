# pip install accelerate

from transformers import AutoProcessor, Gemma3ForConditionalGeneration
from PIL import Image
import requests
import torch

def print_device_info():
    """打印设备信息的辅助函数"""
    print("=" * 60)
    print("系统设备信息:")
    print(f"CUDA是否可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA设备数量: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"  设备 {i}: {torch.cuda.get_device_name(i)}")
        print(f"当前CUDA设备: {torch.cuda.current_device()}")
    print("=" * 60)


# jxie
# git clone https://huggingface.co/google/gemma-3-4b-it-qat-int4-unquantized
# conda activate zzh_baseline

# model_id = "google/gemma-3-12b-it"

# 首先打印系统设备信息
print_device_info()

model_id = "google/gemma-3-4b-it"
local_directory = "./gemma-3-4b-it"

processor = AutoProcessor.from_pretrained(model_id)
# 方法1：移除device_map参数，手动指定GPU设备
# 检查是否有足够的GPU内存
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"将模型加载到设备: {device}")

try:
    model = Gemma3ForConditionalGeneration.from_pretrained(
        local_directory, 
        torch_dtype=torch.bfloat16  # 修正: 使用正确的bfloat16数据类型
    ).to(device).eval()
    print("模型成功加载到GPU")
except RuntimeError as e:
    if "CUDA out of memory" in str(e):
        print("GPU内存不足，尝试方法2或方法3")
        # 回退到方法2：使用更精确的device_map
        model = Gemma3ForConditionalGeneration.from_pretrained(
            local_directory, 
            device_map="cuda:0",  # 明确指定GPU 0
            torch_dtype=torch.bfloat16
        ).eval()
    else:
        raise e

# 检查并打印模型的设备位置
print("=" * 50)
print("模型设备信息:")
print(f"模型主设备: {model.device}")

# 检查模型各个组件的设备位置
if hasattr(model, 'hf_device_map') and model.hf_device_map:
    print("模型组件设备映射:")
    for key, device in model.hf_device_map.items():
        print(f"  {key}: {device}")
else:
    print("模型所有参数设备位置:")
    for name, param in model.named_parameters():
        print(f"  {name}: {param.device}")
        break  # 只打印第一个参数作为示例，避免输出太多

# 显式指定设备（如果需要特定设备）
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"可用设备: {device}")
print(f"CUDA是否可用: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA设备数量: {torch.cuda.device_count()}")
    print(f"当前CUDA设备: {torch.cuda.current_device()}")
    print(f"CUDA设备名称: {torch.cuda.get_device_name()}")

print("=" * 50)

# 方法2：如果您想使用device_map但指定所有层都在GPU上，可以这样做：
# 获取模型层数并创建device map
# device_map = {}
# # 假设模型有多层，将所有层都映射到GPU 0
# for i in range(13):  # gemma-3-4b通常有13层（layers.0到layers.12）
#     device_map[f"model.language_model.layers.{i}"] = 0
# device_map["model.language_model.embed_tokens"] = 0
# device_map["lm_head"] = 0
# device_map["model.multi_modal_projector"] = 0
# 
# model = Gemma3ForConditionalGeneration.from_pretrained(
#     local_directory, 
#     device_map=device_map,
#     torch_dtype=torch.bfloat16
# ).eval()

# 方法3：使用device_map但限制到单一GPU
# model = Gemma3ForConditionalGeneration.from_pretrained(
#     local_directory, 
#     device_map="cuda:0",  # 强制所有层都在GPU 0上
#     torch_dtype=torch.bfloat16
# ).eval()

processor = AutoProcessor.from_pretrained(model_id)

image_path = "/mnt/public/xuezy/test_gemma/happy.png"


prompt_text = "分析图中人物表情, 其表情为neutral, angry, happy, sad, worried, surprise之一"

# 分析判断图中人物表情,表情为neutral, angry, happy, sad, worried, surprise之一

messages = [
    {
        "role": "system",
        "content": [{"type": "text", "text": "You are a helpful assistant."}]
    },
    {
        "role": "user",
        "content": [
            # {"type": "image", "image": "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/bee.jpg"},
            {"type": "image", "image": image_path },
            {"type": "text", "text": prompt_text}        ]
    }
]

# 处理输入并显式指定设备
inputs = processor.apply_chat_template(
    messages, add_generation_prompt=True, tokenize=True,
    return_dict=True, return_tensors="pt"
)

# 显式指定设备转移
print(f"输入数据原始设备: {inputs['input_ids'].device}")
inputs = inputs.to(device, dtype=torch.bfloat16)
print(f"输入数据转移后设备: {inputs['input_ids'].device}")
print(f"模型设备: {next(model.parameters()).device}")

# 确保模型也在正确的设备上（如果使用device_map="auto"，通常已经自动处理）
# 如果需要手动指定设备，可以取消下面这行注释
# model = model.to(device)

input_len = inputs["input_ids"].shape[-1]

with torch.inference_mode():
    generation = model.generate(**inputs, max_new_tokens=100, do_sample=True)
    generation = generation[0][input_len:]

decoded = processor.decode(generation, skip_special_tokens=True)
print(decoded)

# **Overall Impression:** The image is a close-up shot of a vibrant garden scene, 
# focusing on a cluster of pink cosmos flowers and a busy bumblebee. 
# It has a slightly soft, natural feel, likely captured in daylight.
