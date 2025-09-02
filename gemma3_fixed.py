# -*- coding: utf-8 -*-
import torch
from transformers import AutoProcessor, Gemma3ForConditionalGeneration
import json

def main():
    print("🔧 Gemma-3 修正版本 - 匹配AI Studio输出")
    print("=" * 60)
    
    # 配置
    model_id = "google/gemma-3-4b-it"
    local_directory = "./gemma-3-4b-it"
    image_path = "/mnt/public/xuezy/test_gemma/happy.png"
    
    # 优化后的prompt - 更接近AI Studio的格�?    prompt_text = "请仔细观察图片中人物的面部表情，从以下选项中选择最准确的描述：neutral, angry, happy, sad, worried, surprise。请直接回答情感类别�?
    
    print(f"📷 图片路径: {image_path}")
    print(f"📝 优化Prompt: {prompt_text}")
    print()
    
    # 加载处理器和模型
    print("🔄 加载模型组件...")
    processor = AutoProcessor.from_pretrained(local_directory)
    
    # 使用推荐配置加载模型
    model = Gemma3ForConditionalGeneration.from_pretrained(
        local_directory,
        torch_dtype=torch.bfloat16,  # 修正数据类型
        device_map="cuda:0",         # 强制单GPU
        low_cpu_mem_usage=True       # 优化内存使用
    ).eval()
    
    print(f"�?模型加载完成")
    print(f"📍 模型设备: {next(model.parameters()).device}")
    print(f"🔢 数据类型: {next(model.parameters()).dtype}")
    print()
    
    # 构建消息
    messages = [
        {
            "role": "system", 
            "content": [{"type": "text", "text": "You are an expert at analyzing facial expressions in images. Please be precise and direct in your responses."}]
        },
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": prompt_text}
            ]
        }
    ]
    
    # 处理输入
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt"
    )
    
    # 转移到正确设�?    inputs = inputs.to(model.device, dtype=torch.bfloat16)
    input_len = inputs["input_ids"].shape[-1]
    
    print(f"📊 输入token�? {input_len}")
    print()
    
    # 测试多种生成策略
    generation_strategies = [
        {
            "name": "策略1: 确定性生�?(贪婪搜索)",
            "params": {
                "max_new_tokens": 50,
                "do_sample": False,
                "num_beams": 1,
                "pad_token_id": processor.tokenizer.eos_token_id
            }
        },
        {
            "name": "策略2: 低温度采�?(更保�?",
            "params": {
                "max_new_tokens": 50,
                "do_sample": True,
                "temperature": 0.1,
                "top_p": 0.9,
                "top_k": 10,
                "pad_token_id": processor.tokenizer.eos_token_id
            }
        },
        {
            "name": "策略3: 中等温度采样 (平衡)",
            "params": {
                "max_new_tokens": 50,
                "do_sample": True,
                "temperature": 0.3,
                "top_p": 0.9,
                "top_k": 20,
                "pad_token_id": processor.tokenizer.eos_token_id
            }
        },
        {
            "name": "策略4: Beam Search (多路�?",
            "params": {
                "max_new_tokens": 50,
                "do_sample": False,
                "num_beams": 3,
                "early_stopping": True,
                "pad_token_id": processor.tokenizer.eos_token_id
            }
        }
    ]
    
    results = []
    
    for strategy in generation_strategies:
        print(f"🎯 {strategy['name']}")
        print("-" * 50)
        
        with torch.inference_mode():
            generation = model.generate(
                **inputs,
                **strategy['params']
            )
            generation = generation[0][input_len:]
        
        decoded = processor.decode(generation, skip_special_tokens=True).strip()
        
        # 提取情感
        emotions = ['neutral', 'angry', 'happy', 'sad', 'worried', 'surprise']
        detected_emotion = None
        
        for emotion in emotions:
            if emotion.lower() in decoded.lower():
                detected_emotion = emotion
                break
        
        print(f"📤 完整输出: {decoded}")
        print(f"🎭 检测情�? {detected_emotion or '未明确检测到'}")
        
        # 计算置信度（简单方法）
        confidence = "�? if len([e for e in emotions if e.lower() in decoded.lower()]) == 1 else "�?
        print(f"🎯 置信�? {confidence}")
        print()
        
        results.append({
            'strategy': strategy['name'],
            'emotion': detected_emotion,
            'output': decoded,
            'confidence': confidence
        })
    
    # 总结和建�?    print("📋 结果总结:")
    print("=" * 60)
    
    emotion_counts = {}
    for result in results:
        if result['emotion']:
            emotion_counts[result['emotion']] = emotion_counts.get(result['emotion'], 0) + 1
    
    if emotion_counts:
        most_common = max(emotion_counts.items(), key=lambda x: x[1])
        print(f"🏆 最常见结果: {most_common[0]} (出现 {most_common[1]} �?")
        
        if most_common[0] == 'happy':
            print("�?成功！本地模型现在输�?'happy'，与AI Studio一�?)
        else:
            print(f"⚠️  本地模型主要输出 '{most_common[0]}'，AI Studio输出 'happy'")
    
    print("\n💡 如果结果仍不一致，可能的原�?")
    print("1. 🔄 模型版本差异 - AI Studio可能使用了微调版�?)
    print("2. 🖼�? 图像预处理差�?- 分辨率、压缩等")
    print("3. ⚙️  系统配置差异 - CUDA版本、驱动等")
    print("4. 🎲 随机性因�?- 即使相同参数也可能有细微差异")
    
    return results

if __name__ == "__main__":
    main()
