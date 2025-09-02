# 诊断AI Studio与本地模型差异的脚本
import torch
from transformers import AutoProcessor, Gemma3ForConditionalGeneration
from PIL import Image
import json

def test_different_parameters():
    """测试不同参数配置对结果的影响"""
    
    print("=" * 80)
    print("🔍 Gemma-3 模型输出差异诊断工具")
    print("=" * 80)
    
    # 模型配置
    model_id = "google/gemma-3-4b-it"
    local_directory = "./gemma-3-4b-it"
    image_path = "/mnt/public/xuezy/test_gemma/happy.png"
    
    # 修正的prompt
    prompt_text = "分析图中人物表情, 其表情为neutral, angry, happy, sad, worried, surprise之一"
    
    print(f"📷 测试图片: {image_path}")
    print(f"📝 Prompt: {prompt_text}")
    print()
    
    # 消息模板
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
    
    # 加载处理器
    print("🔄 加载处理器...")
    processor = AutoProcessor.from_pretrained(model_id)
    
    # 测试不同的模型加载配置
    test_configs = [
        {
            "name": "配置1: 推荐配置 (bfloat16 + cuda:0)",
            "torch_dtype": torch.bfloat16,
            "device_map": "cuda:0"
        },
        {
            "name": "配置2: Float32 + cuda:0", 
            "torch_dtype": torch.float32,
            "device_map": "cuda:0"
        },
        {
            "name": "配置3: 自动设备映射",
            "torch_dtype": torch.bfloat16,
            "device_map": "auto"
        }
    ]
    
    # 测试不同的生成参数
    generation_configs = [
        {
            "name": "确定性生成 (do_sample=False)",
            "params": {
                "max_new_tokens": 100,
                "do_sample": False,
                "temperature": None,
                "top_p": None,
                "top_k": None
            }
        },
        {
            "name": "随机采样 (temperature=0.7)",
            "params": {
                "max_new_tokens": 100,
                "do_sample": True,
                "temperature": 0.7,
                "top_p": 0.9,
                "top_k": 40
            }
        },
        {
            "name": "低温度采样 (temperature=0.3)",
            "params": {
                "max_new_tokens": 100,
                "do_sample": True,
                "temperature": 0.3,
                "top_p": 0.9,
                "top_k": 40
            }
        }
    ]
    
    results = []
    
    # 只测试推荐配置以节省时间
    config = test_configs[0]
    
    print(f"🚀 测试 {config['name']}")
    print("-" * 60)
    
    try:
        # 加载模型
        print("📥 加载模型...")
        model = Gemma3ForConditionalGeneration.from_pretrained(
            local_directory,
            torch_dtype=config['torch_dtype'],
            device_map=config['device_map']
        ).eval()
        
        print(f"✅ 模型加载成功")
        print(f"📍 模型设备: {next(model.parameters()).device}")
        print(f"🔢 模型数据类型: {next(model.parameters()).dtype}")
        
        # 处理输入
        inputs = processor.apply_chat_template(
            messages, 
            add_generation_prompt=True, 
            tokenize=True,
            return_dict=True, 
            return_tensors="pt"
        )
        
        # 转移到正确设备和数据类型
        inputs = inputs.to(model.device, dtype=config['torch_dtype'])
        input_len = inputs["input_ids"].shape[-1]
        
        print(f"📊 输入token长度: {input_len}")
        print()
        
        # 测试不同生成参数
        for gen_config in generation_configs:
            print(f"🎯 {gen_config['name']}")
            print("-" * 40)
            
            # 清理参数，移除None值
            gen_params = {k: v for k, v in gen_config['params'].items() if v is not None}
            
            with torch.inference_mode():
                generation = model.generate(
                    **inputs,
                    **gen_params
                )
                generation = generation[0][input_len:]
            
            decoded = processor.decode(generation, skip_special_tokens=True)
            
            print(f"📤 输出: {decoded}")
            print()
            
            # 简单的情感提取
            emotions = ['neutral', 'angry', 'happy', 'sad', 'worried', 'surprise']
            detected_emotion = "未检测到"
            for emotion in emotions:
                if emotion.lower() in decoded.lower():
                    detected_emotion = emotion
                    break
            
            result = {
                'config': config['name'],
                'generation': gen_config['name'],
                'emotion_detected': detected_emotion,
                'full_output': decoded,
                'parameters': gen_params
            }
            results.append(result)
            
            print(f"🎭 检测到的情感: {detected_emotion}")
            print("=" * 60)
            print()
        
        del model  # 释放内存
        torch.cuda.empty_cache()
        
    except Exception as e:
        print(f"❌ 错误: {str(e)}")
        print()
    
    # 总结结果
    print("📋 测试总结:")
    print("=" * 80)
    for i, result in enumerate(results, 1):
        print(f"{i}. {result['generation']}")
        print(f"   检测情感: {result['emotion_detected']}")
        print(f"   完整输出: {result['full_output'][:100]}...")
        print()
    
    return results

def print_recommendations():
    """打印推荐的解决方案"""
    print("💡 解决建议:")
    print("=" * 80)
    print("1. 🔧 数据类型修正:")
    print("   - 将 torch.bfloat32 改为 torch.bfloat16")
    print("   - 或使用 torch.float32 (更稳定但占用更多内存)")
    print()
    print("2. 🎯 生成参数优化:")
    print("   - 尝试 do_sample=True, temperature=0.3-0.7")
    print("   - 添加 top_p=0.9, top_k=40")
    print()
    print("3. 📝 Prompt优化:")
    print("   - 使用更明确的指令")
    print("   - 添加示例或上下文")
    print()
    print("4. 🔄 模型版本检查:")
    print("   - 确认本地模型与AI Studio使用相同版本")
    print("   - 检查tokenizer版本一致性")
    print()

if __name__ == "__main__":
    results = test_different_parameters()
    print_recommendations()
