"""
GPU 训练环境设置和检查脚本

这个脚本包含：
1. 数据加载和格式化
2. 模型和 tokenizer 加载
3. LoRA 配置
4. 训练准备检查

适用于 PyTorch + CUDA (GPU) 环境
"""

import os
import re
import torch
from typing import Dict, List, Optional
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training

# ============================================================================
# 配置
# ============================================================================

# GPU 配置
GPU_ID = 0  # 使用的 GPU 编号
os.environ['CUDA_VISIBLE_DEVICES'] = str(GPU_ID)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 模型配置
MODEL_NAME = 'google/gemma-2-2b-it'

# 数据配置
TRAIN_SUBSET_SIZE = 500  # 训练集大小（快速实验用）
TEST_SUBSET_SIZE = 200   # 测试集大小

# LoRA 配置
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = ["q_proj", "v_proj"]  # Gemma2 的注意力投影层

# Tokenization 配置
MAX_LENGTH = 512

print(f"🚀 GPU 训练环境设置")
print(f"="*60)
print(f"设备: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
print(f"模型: {MODEL_NAME}")
print(f"="*60 + "\n")


# ============================================================================
# 数据处理函数
# ============================================================================

def format_gsm8k_example(example: Dict) -> Dict:
    """格式化单个 GSM8K 样本"""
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
    """从文本中提取数值答案"""
    if not text or not isinstance(text, str):
        return None
    
    try:
        # 方法1: 匹配 "#### 数字" 格式
        pattern = r'####\s*([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)'
        match = re.search(pattern, text)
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
    except Exception:
        return None


def tokenize_function(examples: List[Dict], tokenizer, max_length: int = MAX_LENGTH):
    """
    Tokenize 数据（PyTorch 版本）
    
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
        return_tensors='pt'
    )
    
    # 为 causal LM 准备 labels
    encodings['labels'] = encodings['input_ids'].clone()
    
    return encodings


# ============================================================================
# 数据加载
# ============================================================================

def load_gsm8k_data(train_size: int = TRAIN_SUBSET_SIZE, 
                    test_size: int = TEST_SUBSET_SIZE):
    """
    加载 GSM8K 数据集
    
    Args:
        train_size: 训练集大小
        test_size: 测试集大小
        
    Returns:
        (train_data, test_data, formatted_train, formatted_test)
    """
    print("📦 加载 GSM8K 数据集...")
    
    # 加载数据集
    gsm8k = load_dataset('openai/gsm8k', 'main')
    train_data = gsm8k['train']
    test_data = gsm8k['test']
    
    print(f"  原始训练集: {len(train_data):,} 条")
    print(f"  原始测试集: {len(test_data):,} 条")
    
    # 选择子集
    train_subset = train_data.select(range(min(train_size, len(train_data))))
    test_subset = test_data.select(range(min(test_size, len(test_data))))
    
    print(f"  使用训练集: {len(train_subset):,} 条")
    print(f"  使用测试集: {len(test_subset):,} 条")
    
    # 格式化数据
    print("  格式化数据...")
    formatted_train = [format_gsm8k_example(ex) for ex in train_subset]
    formatted_test = [format_gsm8k_example(ex) for ex in test_subset]
    
    print("✓ 数据加载完成\n")
    
    # 显示示例
    print("📝 数据示例:")
    print(f"  Question: {formatted_train[0]['question'][:80]}...")
    print(f"  Prompt 长度: {len(formatted_train[0]['prompt'])} 字符")
    print(f"  Target 长度: {len(formatted_train[0]['target'])} 字符\n")
    
    return train_data, test_data, formatted_train, formatted_test


# ============================================================================
# 模型加载
# ============================================================================

def load_model_and_tokenizer(model_name: str = MODEL_NAME):
    """
    加载模型和 tokenizer（PyTorch 版本）
    
    Args:
        model_name: 模型名称
        
    Returns:
        (model, tokenizer)
    """
    print(f"🤖 加载模型: {model_name}...")
    
    # 加载 tokenizer
    print("  加载 tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # 设置 pad_token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        print(f"  ✓ 设置 pad_token = eos_token")
    
    print(f"  ✓ Tokenizer 加载完成 (vocab size: {len(tokenizer):,})")
    
    # 加载模型
    print("  加载模型...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,  # 使用 FP16 节省显存
        device_map='auto'  # 自动分配到 GPU
    )
    
    print(f"  ✓ 模型加载完成")
    
    # 计算参数量
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  总参数量: {total_params / 1e9:.2f}B")
    
    # 测试推理
    print("  测试模型推理...")
    test_input = tokenizer("Test", return_tensors="pt").to(device)
    with torch.no_grad():
        test_output = model(**test_input)
    print(f"  ✓ 推理测试通过 (输出形状: {test_output.logits.shape})")
    
    print("✓ 模型加载完成\n")
    
    return model, tokenizer


# ============================================================================
# LoRA 配置
# ============================================================================

def setup_lora(model, 
               r: int = LORA_R,
               lora_alpha: int = LORA_ALPHA,
               lora_dropout: float = LORA_DROPOUT,
               target_modules: List[str] = None):
    """
    配置 LoRA
    
    Args:
        model: 基础模型
        r: LoRA rank
        lora_alpha: LoRA alpha
        lora_dropout: LoRA dropout
        target_modules: 目标模块列表
        
    Returns:
        (lora_model, lora_config)
    """
    if target_modules is None:
        target_modules = LORA_TARGET_MODULES
    
    print("🔧 配置 LoRA...")
    
    # 创建 LoRA 配置
    lora_config = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        target_modules=target_modules,
        lora_dropout=lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM
    )
    
    print(f"  LoRA 配置:")
    print(f"    Rank (r): {lora_config.r}")
    print(f"    Alpha: {lora_config.lora_alpha}")
    print(f"    Target modules: {lora_config.target_modules}")
    print(f"    Dropout: {lora_config.lora_dropout}")
    
    # 应用 LoRA
    print("  应用 LoRA 到模型...")
    lora_model = get_peft_model(model, lora_config)
    
    # 计算可训练参数
    trainable_params = sum(p.numel() for p in lora_model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in lora_model.parameters())
    
    print(f"  ✓ LoRA 应用完成")
    print(f"  可训练参数: {trainable_params / 1e6:.2f}M ({trainable_params / total_params * 100:.2f}%)")
    print(f"  总参数: {total_params / 1e9:.2f}B")
    
    print("✓ LoRA 配置完成\n")
    
    return lora_model, lora_config


# ============================================================================
# 训练准备检查
# ============================================================================

def check_training_readiness(model, tokenizer, formatted_train, lora_config):
    """
    检查训练准备状态
    
    Args:
        model: 模型
        tokenizer: Tokenizer
        formatted_train: 格式化的训练数据
        lora_config: LoRA 配置
        
    Returns:
        is_ready (bool)
    """
    print("="*80)
    print("🔍 训练准备状态检查")
    print("="*80 + "\n")
    
    checks = []
    
    # 1. GPU 检查
    print("【1/5】GPU 环境")
    if torch.cuda.is_available():
        print(f"  ✅ CUDA 可用")
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        checks.append(True)
    else:
        print(f"  ❌ CUDA 不可用")
        checks.append(False)
    
    # 2. 模型检查
    print("\n【2/5】模型")
    if model is not None:
        print(f"  ✅ 模型已加载")
        print(f"  类型: {type(model).__name__}")
        checks.append(True)
    else:
        print(f"  ❌ 模型未加载")
        checks.append(False)
    
    # 3. Tokenizer 检查
    print("\n【3/5】Tokenizer")
    if tokenizer is not None:
        print(f"  ✅ Tokenizer 已加载")
        print(f"  词汇表大小: {len(tokenizer):,}")
        checks.append(True)
    else:
        print(f"  ❌ Tokenizer 未加载")
        checks.append(False)
    
    # 4. 数据检查
    print("\n【4/5】训练数据")
    if formatted_train and len(formatted_train) > 0:
        print(f"  ✅ 训练数据已准备")
        print(f"  样本数量: {len(formatted_train):,}")
        checks.append(True)
    else:
        print(f"  ❌ 训练数据未准备")
        checks.append(False)
    
    # 5. LoRA 检查
    print("\n【5/5】LoRA 配置")
    if lora_config is not None:
        print(f"  ✅ LoRA 已配置")
        print(f"  Rank: {lora_config.r}")
        checks.append(True)
    else:
        print(f"  ❌ LoRA 未配置")
        checks.append(False)
    
    # 总结
    print("\n" + "="*80)
    is_ready = all(checks)
    
    if is_ready:
        print("✅ 所有检查通过，可以开始训练！")
    else:
        print("❌ 部分检查未通过，请先完成缺失的步骤")
    
    print("="*80 + "\n")
    
    return is_ready


# ============================================================================
# 完整设置流程
# ============================================================================

def setup_training_environment():
    """
    完整的训练环境设置流程
    
    Returns:
        (model, tokenizer, formatted_train, formatted_test, lora_config)
    """
    print("\n" + "="*80)
    print("🚀 开始设置 GPU 训练环境")
    print("="*80 + "\n")
    
    # 1. 加载数据
    train_data, test_data, formatted_train, formatted_test = load_gsm8k_data()
    
    # 2. 加载模型和 tokenizer
    model, tokenizer = load_model_and_tokenizer()
    
    # 3. 配置 LoRA
    lora_model, lora_config = setup_lora(model)
    
    # 4. 测试 tokenization
    print("🧪 测试 tokenization...")
    sample_batch = [formatted_train[0], formatted_train[1]]
    sample_tokens = tokenize_function(sample_batch, tokenizer)
    print(f"  ✓ Tokenized shape: {sample_tokens['input_ids'].shape}")
    print(f"  ✓ First 20 tokens: {sample_tokens['input_ids'][0][:20].tolist()}\n")
    
    # 5. 检查准备状态
    is_ready = check_training_readiness(
        lora_model, 
        tokenizer, 
        formatted_train, 
        lora_config
    )
    
    if is_ready:
        print("💡 下一步:")
        print("  1. 运行 SFT 训练")
        print("  2. 运行 DPO 训练")
        print("  3. 评估模型性能\n")
    
    return lora_model, tokenizer, formatted_train, formatted_test, lora_config


# ============================================================================
# 主函数
# ============================================================================

if __name__ == '__main__':
    # 运行完整设置
    model, tokenizer, formatted_train, formatted_test, lora_config = setup_training_environment()
    
    print("="*80)
    print("✅ 训练环境设置完成！")
    print("="*80)
    print("\n返回的变量:")
    print("  - model: LoRA 模型")
    print("  - tokenizer: Tokenizer")
    print("  - formatted_train: 格式化的训练数据")
    print("  - formatted_test: 格式化的测试数据")
    print("  - lora_config: LoRA 配置")
    print("\n可以开始训练了！\n")
