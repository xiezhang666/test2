#!/usr/bin/env python3
"""
简单的设备检查和模型位置打印脚本
用于快速检查模型在哪个设备上运行
"""

import torch
from transformers import AutoProcessor, Gemma3ForConditionalGeneration
import sys
import os

def check_system_devices():
    """检查系统可用设备"""
    print("=" * 50)
    print("系统设备检查")
    print("=" * 50)
    
    print(f"PyTorch版本: {torch.__version__}")
    print(f"CUDA是否可用: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        print(f"CUDA版本: {torch.version.cuda}")
        print(f"可用GPU数量: {torch.cuda.device_count()}")
        
        for i in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(i)
            print(f"GPU {i}: {properties.name}")
            print(f"  - 显存: {properties.total_memory / 1024**3:.2f} GB")
            print(f"  - 计算能力: {properties.major}.{properties.minor}")
        
        print(f"当前选择的GPU: {torch.cuda.current_device()}")
    else:
        print("没有可用的CUDA设备，将使用CPU")
    
    print("=" * 50)

def check_model_location(model_path="./gemma-3-4b-it"):
    """检查模型位置"""
    print("模型位置检查")
    print("-" * 30)
    
    if not os.path.exists(model_path):
        print(f"❌ 模型路径不存在: {model_path}")
        return None
    
    print(f"✓ 模型路径存在: {model_path}")
    
    try:
        # 加载模型（仅加载配置，不加载权重）
        print("正在检查模型配置...")
        model = Gemma3ForConditionalGeneration.from_pretrained(
            model_path,
            device_map="auto",
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True
        )
        
        # 检查模型设备
        print_model_device_details(model)
        
        return model
        
    except Exception as e:
        print(f"❌ 加载模型时出错: {e}")
        return None

def print_model_device_details(model):
    """打印模型设备详细信息"""
    print("\n模型设备详细信息:")
    print("-" * 30)
    
    # 检查模型的设备映射
    if hasattr(model, 'hf_device_map') and model.hf_device_map:
        print("🎯 模型使用设备映射 (device_map='auto'):")
        for layer_name, device in model.hf_device_map.items():
            print(f"  {layer_name}: {device}")
    else:
        # 检查参数设备
        devices = set()
        for name, param in model.named_parameters():
            devices.add(str(param.device))
        
        if len(devices) == 1:
            device = devices.pop()
            print(f"🎯 所有模型参数在设备: {device}")
        else:
            print("🎯 模型参数分布在多个设备:")
            for device in devices:
                count = sum(1 for _, param in model.named_parameters() 
                           if str(param.device) == device)
                print(f"  {device}: {count} 个参数")
    
    # 检查模型主设备
    if hasattr(model, 'device'):
        print(f"📍 模型主设备: {model.device}")
    
    # 检查第一个参数设备
    try:
        first_param_device = next(model.parameters()).device
        print(f"📍 第一个参数设备: {first_param_device}")
    except StopIteration:
        print("⚠️  模型没有参数")

def demonstrate_device_control():
    """演示设备控制"""
    print("\n设备控制演示")
    print("-" * 30)
    
    # 创建一个简单的张量
    tensor = torch.randn(3, 3)
    print(f"张量原始设备: {tensor.device}")
    
    if torch.cuda.is_available():
        # 移动到GPU
        tensor_gpu = tensor.to('cuda')
        print(f"移动到GPU后: {tensor_gpu.device}")
        
        # 移回CPU
        tensor_cpu = tensor_gpu.to('cpu')
        print(f"移回CPU后: {tensor_cpu.device}")
        
        # 使用.cuda()方法
        tensor_cuda = tensor.cuda()
        print(f"使用.cuda()方法: {tensor_cuda.device}")
    else:
        print("没有CUDA设备，跳过GPU演示")

def main():
    """主函数"""
    print("模型设备位置检查工具")
    print("=" * 50)
    
    # 1. 检查系统设备
    check_system_devices()
    
    # 2. 检查模型位置
    model = check_model_location()
    
    # 3. 演示设备控制
    demonstrate_device_control()
    
    # 4. 总结建议
    print("\n设备使用建议:")
    print("-" * 30)
    if torch.cuda.is_available():
        print("✓ 推荐使用 device_map='auto' 让模型自动选择最优设备")
        print("✓ 确保输入数据使用 .to(model.device) 移动到模型设备")
        print("✓ 可以使用 torch.cuda.empty_cache() 清理GPU缓存")
    else:
        print("✓ 在CPU模式下运行，确保有足够的内存")
        print("✓ 考虑使用较小的模型或量化版本")
    
    print("=" * 50)

if __name__ == "__main__":
    main()
