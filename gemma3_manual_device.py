# 手动设备管理示例
# 展示如何显式指定 .to(device) 而不使用 device_map="auto"

from transformers import AutoProcessor, Gemma3ForConditionalGeneration
from PIL import Image
import torch

def get_optimal_device():
    """获取最优设备"""
    if torch.cuda.is_available():
        # 选择内存最多的GPU
        best_device = 0
        max_memory = 0
        for i in range(torch.cuda.device_count()):
            memory = torch.cuda.get_device_properties(i).total_memory
            if memory > max_memory:
                max_memory = memory
                best_device = i
        return torch.device(f"cuda:{best_device}")
    else:
        return torch.device("cpu")

def print_model_device_info(model, model_name="模型"):
    """打印模型设备信息"""
    print(f"\n{model_name}设备信息:")
    print("-" * 40)
    
    # 检查模型是否有明确的设备属性
    if hasattr(model, 'device'):
        print(f"模型主设备: {model.device}")
    
    # 检查第一个参数的设备
    try:
        first_param_device = next(model.parameters()).device
        print(f"第一个参数设备: {first_param_device}")
    except StopIteration:
        print("模型没有参数")
    
    # 如果是多GPU设置，检查设备映射
    if hasattr(model, 'hf_device_map') and model.hf_device_map:
        print("模型组件设备映射:")
        for key, device in model.hf_device_map.items():
            print(f"  {key}: {device}")
    
    print("-" * 40)

def main():
    print("=" * 60)
    print("手动设备管理示例")
    print("=" * 60)
    
    # 1. 获取最优设备
    device = get_optimal_device()
    print(f"选择的设备: {device}")
    print(f"设备类型: {device.type}")
    if device.type == 'cuda':
        print(f"GPU名称: {torch.cuda.get_device_name(device)}")
        print(f"GPU内存: {torch.cuda.get_device_properties(device).total_memory / 1024**3:.2f} GB")
    
    # 2. 加载模型和处理器
    model_id = "google/gemma-3-4b-it"
    local_directory = "./gemma-3-4b-it"
    
    print(f"\n正在加载模型: {model_id}")
    print("(使用手动设备管理)")
    
    # 加载处理器
    processor = AutoProcessor.from_pretrained(model_id)
    
    # 加载模型（不使用device_map="auto"）
    model = Gemma3ForConditionalGeneration.from_pretrained(
        local_directory,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True  # 节省CPU内存
    ).eval()
    
    # 手动将模型移动到指定设备
    print(f"\n正在将模型移动到设备: {device}")
    model = model.to(device)
    
    # 打印模型设备信息
    print_model_device_info(model)
    
    # 3. 准备输入数据
    image_path = "/mnt/public/xuezy/test_gemma/happy.png"
    prompt_text = "分析图中人物表情,表情为neutral, angry, happy, sad, worried, surprise之一"
    
    messages = [
        {
            "role": "system",
            "content": [{"type": "text", "text": "You are a helpful assistant."}]
        },
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": prompt_text}
            ]
        }
    ]
    
    # 4. 处理输入并显式指定设备
    print(f"\n正在处理输入数据...")
    inputs = processor.apply_chat_template(
        messages, 
        add_generation_prompt=True, 
        tokenize=True,
        return_dict=True, 
        return_tensors="pt"
    )
    
    print(f"输入数据原始设备: {inputs['input_ids'].device}")
    
    # 显式将输入数据移动到模型设备
    inputs = inputs.to(device, dtype=torch.bfloat16)
    
    print(f"输入数据目标设备: {inputs['input_ids'].device}")
    print(f"模型设备: {next(model.parameters()).device}")
    
    # 验证设备一致性
    assert inputs['input_ids'].device == next(model.parameters()).device, "设备不一致！"
    print("✓ 设备一致性检查通过")
    
    # 5. 生成文本
    print(f"\n正在生成文本...")
    input_len = inputs["input_ids"].shape[-1]
    
    with torch.inference_mode():
        generation = model.generate(
            **inputs, 
            max_new_tokens=100, 
            do_sample=False
        )
        generation = generation[0][input_len:]
    
    # 6. 解码输出
    decoded = processor.decode(generation, skip_special_tokens=True)
    
    print(f"\n生成结果:")
    print("-" * 40)
    print(decoded)
    print("-" * 40)
    
    # 7. 显示内存使用情况
    if device.type == 'cuda':
        print(f"\nGPU内存使用情况:")
        print(f"已分配内存: {torch.cuda.memory_allocated(device) / 1024**3:.2f} GB")
        print(f"缓存内存: {torch.cuda.memory_reserved(device) / 1024**3:.2f} GB")
    
    print("=" * 60)
    print("完成!")

if __name__ == "__main__":
    main()
