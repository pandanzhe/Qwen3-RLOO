#!/usr/bin/env python3
"""
DPO 训练环境测试脚本

在运行完整训练之前，使用此脚本验证：
1. GPU 可用性
2. 数据文件存在
3. 模型路径正确
4. 依赖包安装

Usage:
    python GPU_train/test_setup.py
"""

import os
import sys
import json

def print_section(title):
    """打印分节标题"""
    print("\n" + "="*80)
    print(f"  {title}")
    print("="*80)


def test_gpu():
    """测试 GPU 环境"""
    print_section("1. GPU 环境检查")
    
    try:
        import torch
        print(f"✓ PyTorch 已安装: {torch.__version__}")
        
        if torch.cuda.is_available():
            num_gpus = torch.cuda.device_count()
            print(f"✓ CUDA 可用")
            print(f"✓ GPU 数量: {num_gpus}")
            
            for i in range(num_gpus):
                name = torch.cuda.get_device_name(i)
                memory = torch.cuda.get_device_properties(i).total_memory / 1024**3
                print(f"  GPU {i}: {name} ({memory:.1f} GB)")
            
            return True
        else:
            print("✗ CUDA 不可用")
            return False
            
    except ImportError:
        print("✗ PyTorch 未安装")
        print("  安装: pip install torch")
        return False


def test_dependencies():
    """测试依赖包"""
    print_section("2. 依赖包检查")
    
    packages = {
        'torch': 'PyTorch',
        'transformers': 'Transformers',
        'peft': 'PEFT (LoRA)',
        'datasets': 'Datasets',
        'numpy': 'NumPy',
    }
    
    all_ok = True
    for package, name in packages.items():
        try:
            __import__(package)
            print(f"✓ {name} 已安装")
        except ImportError:
            print(f"✗ {name} 未安装")
            print(f"  安装: pip install {package}")
            all_ok = False
    
    return all_ok


def test_data_files():
    """测试数据文件"""
    print_section("3. 数据文件检查")
    
    data_dir = '/root/Train-RL/Data/Data'
    train_file = os.path.join(data_dir, 'gsm8k_train.jsonl')
    test_file = os.path.join(data_dir, 'gsm8k_test.jsonl')
    
    all_ok = True
    
    # 检查目录
    if os.path.exists(data_dir):
        print(f"✓ 数据目录存在: {data_dir}")
    else:
        print(f"✗ 数据目录不存在: {data_dir}")
        all_ok = False
    
    # 检查训练集
    if os.path.exists(train_file):
        size = os.path.getsize(train_file) / 1024 / 1024
        print(f"✓ 训练集存在: {train_file} ({size:.1f} MB)")
        
        # 尝试读取第一行
        try:
            with open(train_file, 'r') as f:
                first_line = f.readline()
                data = json.loads(first_line)
                if 'question' in data and 'answer' in data:
                    print(f"  ✓ 数据格式正确")
                else:
                    print(f"  ✗ 数据格式错误（缺少 question 或 answer 字段）")
                    all_ok = False
        except Exception as e:
            print(f"  ✗ 读取失败: {e}")
            all_ok = False
    else:
        print(f"✗ 训练集不存在: {train_file}")
        all_ok = False
    
    # 检查测试集
    if os.path.exists(test_file):
        size = os.path.getsize(test_file) / 1024 / 1024
        print(f"✓ 测试集存在: {test_file} ({size:.1f} MB)")
    else:
        print(f"✗ 测试集不存在: {test_file}")
        all_ok = False
    
    if not all_ok:
        print("\n💡 提示: 参考 MANUAL_DOWNLOAD_GUIDE.md 下载数据")
    
    return all_ok


def test_model_path():
    """测试模型路径"""
    print_section("4. 模型路径检查")
    
    model_dir = '/root/Train-RL/models'
    model_name = 'gemma-2-2b-it'
    model_path = os.path.join(model_dir, model_name)
    
    all_ok = True
    
    # 检查模型目录
    if os.path.exists(model_dir):
        print(f"✓ 模型目录存在: {model_dir}")
    else:
        print(f"✗ 模型目录不存在: {model_dir}")
        all_ok = False
    
    # 检查具体模型
    if os.path.exists(model_path):
        print(f"✓ 模型存在: {model_path}")
        
        # 检查关键文件
        key_files = ['config.json', 'tokenizer.json', 'tokenizer_config.json']
        for file in key_files:
            file_path = os.path.join(model_path, file)
            if os.path.exists(file_path):
                print(f"  ✓ {file}")
            else:
                print(f"  ✗ {file} 缺失")
                all_ok = False
    else:
        print(f"⚠️  本地模型不存在: {model_path}")
        print(f"   脚本会尝试从 Hugging Face 下载")
        print(f"   确保网络可以访问 hf-mirror.com")
    
    return all_ok


def test_output_dir():
    """测试输出目录"""
    print_section("5. 输出目录检查")
    
    output_dir = '/root/Train-RL/outputs/dpo'
    
    if os.path.exists(output_dir):
        print(f"✓ 输出目录存在: {output_dir}")
    else:
        print(f"⚠️  输出目录不存在: {output_dir}")
        print(f"   脚本会自动创建")
        try:
            os.makedirs(output_dir, exist_ok=True)
            print(f"✓ 输出目录已创建")
        except Exception as e:
            print(f"✗ 创建失败: {e}")
            return False
    
    # 检查写入权限
    test_file = os.path.join(output_dir, '.test_write')
    try:
        with open(test_file, 'w') as f:
            f.write('test')
        os.remove(test_file)
        print(f"✓ 输出目录可写")
        return True
    except Exception as e:
        print(f"✗ 输出目录不可写: {e}")
        return False


def test_simple_inference():
    """测试简单推理"""
    print_section("6. 模型推理测试（可选）")
    
    try:
        import torch
        from transformers import AutoTokenizer
        
        print("尝试加载 tokenizer...")
        
        # 尝试从本地加载
        model_path = '/root/Train-RL/models/gemma-2-2b-it'
        if os.path.exists(model_path):
            tokenizer = AutoTokenizer.from_pretrained(model_path)
            print(f"✓ Tokenizer 加载成功（本地）")
        else:
            print(f"⚠️  跳过推理测试（本地模型不存在）")
            return True
        
        # 测试 tokenization
        test_text = "Hello, world!"
        tokens = tokenizer(test_text, return_tensors="pt")
        print(f"✓ Tokenization 测试通过")
        print(f"  输入: '{test_text}'")
        print(f"  Token IDs: {tokens['input_ids'][0].tolist()[:10]}...")
        
        return True
        
    except Exception as e:
        print(f"⚠️  推理测试失败: {e}")
        print(f"   这不影响训练，可以继续")
        return True


def main():
    """主测试流程"""
    print("\n" + "="*80)
    print("  DPO 训练环境测试")
    print("="*80)
    
    results = []
    
    # 运行所有测试
    results.append(("GPU 环境", test_gpu()))
    results.append(("依赖包", test_dependencies()))
    results.append(("数据文件", test_data_files()))
    results.append(("模型路径", test_model_path()))
    results.append(("输出目录", test_output_dir()))
    results.append(("推理测试", test_simple_inference()))
    
    # 总结
    print_section("测试总结")
    
    passed = sum(1 for _, ok in results if ok)
    total = len(results)
    
    for name, ok in results:
        status = "✓ 通过" if ok else "✗ 失败"
        print(f"  {name:12s}: {status}")
    
    print(f"\n总计: {passed}/{total} 项通过")
    
    if passed == total:
        print("\n" + "="*80)
        print("✅ 所有测试通过！可以开始训练")
        print("="*80)
        print("\n运行训练:")
        print("  python Tunix_hackthon/GPU_train/DPO_train.py")
        print("\n或查看快速启动指南:")
        print("  cat Tunix_hackthon/GPU_train/RUN_DPO_TRAINING.md")
        return 0
    else:
        print("\n" + "="*80)
        print("⚠️  部分测试未通过")
        print("="*80)
        print("\n请先解决上述问题，然后重新运行此测试脚本")
        return 1


if __name__ == '__main__':
    sys.exit(main())
