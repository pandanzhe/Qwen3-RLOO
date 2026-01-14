"""
Dataset loader and formatter for GSM8K - GPU/PyTorch 版本

This script downloads `openai/gsm8k`, formats examples into prompt/target pairs,
and saves train/test splits as JSONL files for later use.

适配说明：
- 从 JAX/Flax (TPU) 改为 PyTorch + CUDA (GPU)
- 使用 torch 和 transformers 的 PyTorch 版本
- 支持 GPU 加速训练

Usage:
    python GPU_train/loader_gpu.py
"""

import os
import re
import json
from typing import Dict, List, Optional
from datasets import load_dataset
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# ============================================================================
# 数据格式化函数
# ============================================================================

def format_gsm8k_example(example: Dict) -> Dict:
    """
    格式化单个 GSM8K 样本
    
    Args:
        example: 包含 'question' 和 'answer' 的字典
        
    Returns:
        格式化后的字典，包含 prompt, target, question
    """
    question = example.get('question', '').strip()
    answer = example.get('answer', '').strip()
    
    prompt = (
        'You are a careful math tutor.\n'
        'Solve the following problem step by step. '
        'First think through the reasoning, then give the final answer.\n\n'
        f'Question: {question}\n\n'
    )
    
    return {
        'prompt': prompt,
        'target': answer,
        'question': question
    }


def parse_answer(text: str) -> Optional[float]:
    """
    从文本中提取数值答案
    
    Args:
        text: 包含答案的文本
        
    Returns:
        提取的数值，如果无法解析则返回 None
    """
    if not text or not isinstance(text, str):
        return None
    
    try:
        # 方法1: 优先匹配 "#### 数字" 格式
        pattern1 = r'####\s*([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)'
        match = re.search(pattern1, text)
        if match:
            return float(match.group(1))
        
        # 方法2: 从最后一行提取数字
        lines = text.strip().splitlines()
        for line in reversed(lines):
            numbers = re.findall(r'[-+]?[0-9]*\.?[0-9]+', line)
            if numbers:
                try:
                    return float(numbers[-1])
                except ValueError:
                    continue
        
        return None
        
    except Exception as e:
        print(f"Warning: Failed to parse answer: {e}")
        return None


# ============================================================================
# 数据保存函数
# ============================================================================

def save_jsonl(items: List[Dict], path: str):
    """保存数据为 JSONL 格式"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    print(f"✓ 已保存 {len(items)} 条数据到 {path}")


def download_and_prepare(
    save_dir: str = './Data',
    train_limit: Optional[int] = None,
    test_limit: Optional[int] = None
):
    """
    下载并准备 GSM8K 数据集
    
    Args:
        save_dir: 保存目录
        train_limit: 训练集数量限制（None 表示全部）
        test_limit: 测试集数量限制（None 表示全部）
        
    Returns:
        (train_path, test_path) 元组
    """
    os.makedirs(save_dir, exist_ok=True)
    
    print('='*60)
    print('Loading GSM8K dataset from Hugging Face Hub...')
    print('='*60)
    
    ds = load_dataset('openai/gsm8k', 'main')
    train = ds['train']
    test = ds['test']
    
    print(f'\n原始数据集大小:')
    print(f'  训练集: {len(train):,} 条')
    print(f'  测试集: {len(test):,} 条')
    
    # 应用数量限制
    if train_limit:
        train = train.select(range(min(train_limit, len(train))))
        print(f'\n✂️  训练集限制为: {len(train):,} 条')
    
    if test_limit:
        test = test.select(range(min(test_limit, len(test))))
        print(f'✂️  测试集限制为: {len(test):,} 条')
    
    # 格式化数据
    print(f'\n格式化数据...')
    formatted_train = [format_gsm8k_example(x) for x in train]
    formatted_test = [format_gsm8k_example(x) for x in test]
    
    # 保存文件
    train_path = os.path.join(save_dir, 'gsm8k_train.jsonl')
    test_path = os.path.join(save_dir, 'gsm8k_test.jsonl')
    sample_path = os.path.join(save_dir, 'gsm8k_sample.jsonl')
    
    save_jsonl(formatted_train, train_path)
    save_jsonl(formatted_test, test_path)
    save_jsonl(formatted_train[:10], sample_path)
    
    print(f'\n✅ 数据准备完成！')
    print(f'   训练集: {train_path}')
    print(f'   测试集: {test_path}')
    print(f'   示例集: {sample_path}')
    
    return train_path, test_path


# ============================================================================
# GPU 训练准备检查（PyTorch 版本）
# ============================================================================

def check_training_readiness():
    """
    全面检查 GPU 训练环境是否就绪
    
    Returns:
        (results_dict, is_ready) 元组
    """
    print("=" * 80)
    print("🔍 GPU 训练准备状态检查")
    print("=" * 80)
    
    results = {
        'environment': False,
        'model': False,
        'tokenizer': False,
        'dataset': False,
        'formatted_data': False,
        'lora_config': False,
        'ready_for_training': False
    }
    
    # 1. 检查 GPU 环境
    print("\n【1/6】检查 GPU 环境...")
    try:
        import torch
        
        cuda_available = torch.cuda.is_available()
        print(f"    ✓ PyTorch 版本: {torch.__version__}")
        print(f"    ✓ CUDA 可用: {cuda_available}")
        
        if cuda_available:
            gpu_count = torch.cuda.device_count()
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
            
            print(f"    ✓ GPU 数量: {gpu_count}")
            print(f"    ✓ GPU 型号: {gpu_name}")
            print(f"    ✓ GPU 显存: {gpu_memory:.1f} GB")
            print(f"    ✅ 运行在 GPU 上（推荐）")
            results['environment'] = True
        else:
            print(f"    ⚠️  CUDA 不可用，将使用 CPU（不推荐）")
            print(f"    建议: 确保安装了 CUDA 版本的 PyTorch")
            results['environment'] = True  # 仍然可以运行
            
    except Exception as e:
        print(f"    ✗ 环境检查失败: {e}")
        results['environment'] = False
    
    # 2. 检查模型
    print("\n【2/6】检查模型...")
    try:
        # 检查全局变量中是否有模型
        if 'model' in globals() and globals()['model'] is not None:
            model = globals()['model']
            model_type = type(model).__name__
            print(f"    ✓ 模型已加载: {model_type}")
            
            # 检查模型设备
            if hasattr(model, 'device'):
                print(f"    ✓ 模型设备: {model.device}")
            
            # 计算参数量
            try:
                total_params = sum(p.numel() for p in model.parameters())
                trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
                print(f"    ✓ 总参数量: {total_params / 1e9:.2f}B")
                print(f"    ✓ 可训练参数: {trainable_params / 1e6:.2f}M")
            except:
                pass
            
            # 测试模型推理
            if 'tokenizer' in globals() and globals()['tokenizer'] is not None:
                tokenizer = globals()['tokenizer']
                test_input = tokenizer("Test", return_tensors="pt")
                if torch.cuda.is_available():
                    test_input = {k: v.cuda() for k, v in test_input.items()}
                
                with torch.no_grad():
                    test_output = model(**test_input)
                
                print(f"    ✓ 模型推理测试通过")
                print(f"    输出形状: {test_output.logits.shape}")
            
            results['model'] = True
        else:
            print("    ✗ 模型未加载")
            print("    提示: 请先运行模型加载代码")
            results['model'] = False
            
    except Exception as e:
        print(f"    ✗ 模型检查失败: {e}")
        results['model'] = False
    
    # 3. 检查 Tokenizer
    print("\n【3/6】检查 Tokenizer...")
    try:
        if 'tokenizer' in globals() and globals()['tokenizer'] is not None:
            tokenizer = globals()['tokenizer']
            vocab_size = len(tokenizer)
            print(f"    ✓ Tokenizer 已加载")
            print(f"    ✓ 词汇表大小: {vocab_size:,}")
            
            # 检查 pad_token
            if hasattr(tokenizer, 'pad_token') and tokenizer.pad_token:
                print(f"    ✓ pad_token 已设置: {tokenizer.pad_token}")
            else:
                print("    ⚠️  pad_token 未设置（建议设置为 eos_token）")
            
            results['tokenizer'] = True
        else:
            print("    ✗ Tokenizer 未加载")
            print("    提示: 请先运行 tokenizer 加载代码")
            results['tokenizer'] = False
            
    except Exception as e:
        print(f"    ✗ Tokenizer 检查失败: {e}")
        results['tokenizer'] = False
    
    # 4. 检查原始数据集
    print("\n【4/6】检查数据集...")
    try:
        if 'train_data' in globals() and globals()['train_data'] is not None:
            train_data = globals()['train_data']
            train_size = len(train_data)
            print(f"    ✓ 训练集已加载: {train_size:,} 条")
            results['dataset'] = True
        else:
            print("    ✗ 训练集未加载")
            print("    提示: 请先运行数据加载代码")
            results['dataset'] = False
        
        if 'test_data' in globals() and globals()['test_data'] is not None:
            test_data = globals()['test_data']
            test_size = len(test_data)
            print(f"    ✓ 测试集已加载: {test_size:,} 条")
        else:
            print("    ⚠️  测试集未加载（可选）")
            
    except Exception as e:
        print(f"    ✗ 数据集检查失败: {e}")
        results['dataset'] = False
    
    # 5. 检查格式化数据
    print("\n【5/6】检查格式化数据...")
    try:
        if 'formatted_train' in globals() and globals()['formatted_train'] is not None:
            formatted_train = globals()['formatted_train']
            formatted_size = len(formatted_train)
            print(f"    ✓ 格式化训练数据: {formatted_size:,} 条")
            
            # 检查数据格式
            if formatted_size > 0:
                sample = formatted_train[0]
                if 'prompt' in sample and 'target' in sample:
                    print(f"    ✓ 数据格式正确（包含 prompt 和 target）")
                    print(f"    示例 prompt 长度: {len(sample['prompt'])} 字符")
                    print(f"    示例 target 长度: {len(sample['target'])} 字符")
                    results['formatted_data'] = True
                else:
                    print("    ✗ 数据格式不正确（缺少 prompt 或 target）")
                    results['formatted_data'] = False
            else:
                print("    ✗ 格式化数据为空")
                results['formatted_data'] = False
        else:
            print("    ✗ 格式化数据未准备")
            print("    提示: 请先运行数据格式化代码")
            results['formatted_data'] = False
            
    except Exception as e:
        print(f"    ✗ 格式化数据检查失败: {e}")
        results['formatted_data'] = False
    
    # 6. 检查 LoRA 配置
    print("\n【6/6】检查 LoRA 配置...")
    try:
        if 'lora_config' in globals() and globals()['lora_config'] is not None:
            lora_config = globals()['lora_config']
            print(f"    ✓ LoRA 配置已设置")
            
            if hasattr(lora_config, 'r'):
                print(f"    ✓ LoRA rank (r): {lora_config.r}")
            if hasattr(lora_config, 'lora_alpha'):
                print(f"    ✓ LoRA alpha: {lora_config.lora_alpha}")
            if hasattr(lora_config, 'target_modules'):
                print(f"    ✓ 目标模块: {lora_config.target_modules}")
            if hasattr(lora_config, 'lora_dropout'):
                print(f"    ✓ LoRA dropout: {lora_config.lora_dropout}")
            
            results['lora_config'] = True
        else:
            print("    ✗ LoRA 配置未设置")
            print("    提示: 请先运行 LoRA 配置代码")
            results['lora_config'] = False
            
    except Exception as e:
        print(f"    ✗ LoRA 配置检查失败: {e}")
        results['lora_config'] = False
    
    # 综合判断
    print("\n" + "=" * 80)
    print("📊 检查结果汇总")
    print("=" * 80)
    
    required_checks = ['environment', 'model', 'tokenizer', 'formatted_data', 'lora_config']
    all_ready = all(results[check] for check in required_checks)
    
    for check_name in required_checks:
        status = "✅" if results[check_name] else "❌"
        print(f"  {status} {check_name.replace('_', ' ').title()}")
    
    print("\n" + "=" * 80)
    
    if all_ready:
        print("✅ 所有必需组件已就绪，可以开始训练！")
        print("=" * 80)
        print("\n💡 下一步操作:")
        print("  1. 运行 SFT 训练代码")
        print("  2. 训练完成后运行 DPO 训练")
        print("  3. 最后运行评估代码")
        results['ready_for_training'] = True
    else:
        print("❌ 部分组件未就绪，请先完成缺失的步骤")
        print("=" * 80)
        print("\n🔧 需要完成的步骤:")
        
        if not results['environment']:
            print("  - 安装 CUDA 版本的 PyTorch")
        if not results['model'] or not results['tokenizer']:
            print("  - 运行模型和 tokenizer 加载代码")
        if not results['dataset']:
            print("  - 运行数据加载代码")
        if not results['formatted_data']:
            print("  - 运行数据格式化代码")
        if not results['lora_config']:
            print("  - 运行 LoRA 配置代码")
        
        results['ready_for_training'] = False
    
    return results, all_ready


# ============================================================================
# Tokenization 函数（PyTorch 版本）
# ============================================================================

def tokenize_function(examples: List[Dict], tokenizer, max_length: int = 512):
    """
    将文本数据 tokenize 为模型输入格式（PyTorch 版本）
    
    Args:
        examples: 格式化后的样本列表
        tokenizer: HuggingFace tokenizer
        max_length: 最大序列长度
        
    Returns:
        包含 input_ids, attention_mask, labels 的字典
    """
    # 合并 prompt 和 target
    texts = [ex['prompt'] + ex['target'] for ex in examples]
    
    # Tokenize
    encodings = tokenizer(
        texts,
        truncation=True,
        max_length=max_length,
        padding='max_length',
        return_tensors='pt'  # PyTorch tensors
    )
    
    # 为 causal LM 准备 labels（input_ids 的副本）
    encodings['labels'] = encodings['input_ids'].clone()
    
    return encodings


# ============================================================================
# 主函数
# ============================================================================

if __name__ == '__main__':
    # 下载并准备数据集
    print("\n" + "="*80)
    print("GSM8K 数据集下载与准备 - GPU 版本")
    print("="*80 + "\n")
    
    # 设置保存目录
    base_dir = os.path.dirname(os.path.dirname(__file__))
    data_dir = os.path.join(base_dir, 'Data')
    
    # 下载完整数据集（可以设置 train_limit 和 test_limit 来限制数量）
    train_path, test_path = download_and_prepare(
        save_dir=data_dir,
        train_limit=None,  # None 表示使用全部数据
        test_limit=None
    )
    
    print('\n' + "="*80)
    print('✅ 数据准备完成！')
    print("="*80)
    print(f'\n文件位置:')
    print(f'  训练集: {train_path}')
    print(f'  测试集: {test_path}')
    print(f'\n可以开始训练了！')
