"""
Tunix GSM8K 训练系统 - GRPO (Group Relative Policy Optimization) 版本
GPU A100 40G 优化版本 - PyTorch实现

GRPO 算法说明：
- 使用组内相对奖励进行策略优化
- 比PPO更简单，不需要价值网络
- 通过组内比较减少方差
- 适合数学推理等需要精确答案的任务

GPU优化：
- PyTorch + CUDA实现
- 混合精度训练（FP16）
- 梯度累积支持
- 显存优化配置
- 单卡A100 40G训练

参考论文: Group Relative Policy Optimization
"""

import re
import json
import math
import os
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler

# GPU配置
GPU_ID = 2  # GRPO使用GPU 2
os.environ['CUDA_VISIBLE_DEVICES'] = str(GPU_ID)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = False

print(f"GRPO Trainer - Using device: {device}")
print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
print(f"CUDA Available: {torch.cuda.is_available()}")

# ============================================================================
# 1. 数据格式化模块
# ============================================================================

def format_gsm8k_example(example: Dict) -> Dict:
    """
    格式化单个 GSM8K 样本为训练格式
    
    改进点：
    - 更清晰的提示模板
    - 明确要求输出格式
    - 添加错误处理
    
    Args:
        example: 包含 'question' 和 'answer' 的字典
        
    Returns:
        {
            'prompt': str,  # 格式化的提示
            'target': str   # 目标输出（包含推理和答案）
        }
    """
    try:
        question = example['question'].strip()
        answer = example['answer'].strip()
        
        # 改进的提示模板 - 更明确地要求格式
        prompt = (
            "You are a careful math tutor.\n"
            "Solve the following problem step by step.\n"
            "First, think through the reasoning carefully.\n"
            "Then, provide the final answer in the format: #### [number]\n\n"
            f"Question: {question}\n\n"
            "Let's solve this step by step:\n"
        )
        
        return {
            'prompt': prompt,
            'target': answer,
            'question': question,  # 保留原始问题用于后续处理
            'answer_value': parse_answer(answer)  # 预解析答案值
        }
    except Exception as e:
        print(f"Warning: Failed to format example: {e}")
        return None


def batch_format_data(examples: List[Dict], verbose: bool = True) -> List[Dict]:
    """
    批量格式化数据
    
    改进点：
    - 添加进度显示
    - 过滤无效样本
    - 统计信息
    
    Args:
        examples: 样本列表
        verbose: 是否显示详细信息
        
    Returns:
        格式化后的样本列表
    """
    formatted = []
    failed = 0
    
    for i, ex in enumerate(examples):
        result = format_gsm8k_example(ex)
        if result is not None:
            formatted.append(result)
        else:
            failed += 1
            
        if verbose and (i + 1) % 100 == 0:
            print(f"Processed {i + 1}/{len(examples)} examples...")
    
    if verbose:
        print(f"\n✅ Formatting complete:")
        print(f"   Success: {len(formatted)}")
        print(f"   Failed: {failed}")
        print(f"   Success rate: {len(formatted)/len(examples)*100:.1f}%")
    
    return formatted


# ============================================================================
# 2. 答案解析模块
# ============================================================================

def parse_answer(text: str) -> Optional[float]:
    """
    从文本中提取数值答案
    
    改进点：
    - 更鲁棒的正则表达式
    - 支持多种数字格式
    - 详细的错误处理
    
    Args:
        text: 包含答案的文本
        
    Returns:
        数值答案，如果解析失败返回 None
    """
    if not text or not isinstance(text, str):
        return None
    
    try:
        # 方法1: 优先匹配 "#### 数字" 格式
        pattern1 = r'####\s*([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)'
        match = re.search(pattern1, text)
        if match:
            return float(match.group(1))
        
        # 方法2: 如果没有 ####，尝试从最后一行提取数字
        lines = text.strip().split('\n')
        for line in reversed(lines):
            # 查找行中的数字
            numbers = re.findall(r'[-+]?[0-9]*\.?[0-9]+', line)
            if numbers:
                try:
                    return float(numbers[-1])  # 返回最后一个数字
                except ValueError:
                    continue
        
        return None
        
    except Exception as e:
        print(f"Warning: Failed to parse answer from text: {e}")
        return None


def validate_answer_parsing(test_cases: List[Tuple[str, float]]) -> None:
    """
    验证答案解析函数的正确性
    
    Args:
        test_cases: (text, expected_value) 元组列表
    """
    print("=" * 60)
    print("Testing Answer Parser")
    print("=" * 60)
    
    passed = 0
    failed = 0
    
    for text, expected in test_cases:
        result = parse_answer(text)
        if result is not None and abs(result - expected) < 1e-6:
            passed += 1
            print(f"✓ PASS: '{text[:50]}...' -> {result}")
        else:
            failed += 1
            print(f"✗ FAIL: '{text[:50]}...' -> {result} (expected {expected})")
    
    print(f"\nResults: {passed} passed, {failed} failed")
    print("=" * 60)


# ============================================================================
# 3. GRPO 奖励函数模块
# ============================================================================

class RewardFunction:
    """
    GRPO 奖励函数类
    
    改进点：
    - 可配置的奖励权重
    - 详细的奖励分解
    - 支持多种奖励策略
    """
    
    def __init__(
        self,
        correct_reward: float = 1.0,
        partial_reward: float = 0.3,
        format_reward: float = 0.1,
        wrong_penalty: float = -0.1,
        no_answer_penalty: float = -0.2,
        tolerance: float = 0.1
    ):
        """
        初始化奖励函数
        
        Args:
            correct_reward: 完全正确的奖励
            partial_reward: 容差内正确的奖励
            format_reward: 格式规范的奖励
            wrong_penalty: 答案错误的惩罚
            no_answer_penalty: 无法解析答案的惩罚
            tolerance: 容差比例（默认 10%）
        """
        self.correct_reward = correct_reward
        self.partial_reward = partial_reward
        self.format_reward = format_reward
        self.wrong_penalty = wrong_penalty
        self.no_answer_penalty = no_answer_penalty
        self.tolerance = tolerance
        
    def __call__(
        self,
        question: str,
        generated_text: str,
        ground_truth_answer: str,
        verbose: bool = False
    ) -> float:
        """
        计算奖励分数
        
        Args:
            question: 问题文本
            generated_text: 模型生成的文本
            ground_truth_answer: 标准答案（包含 #### 标记）
            verbose: 是否显示详细信息
            
        Returns:
            奖励分数
        """
        reward = 0.0
        reward_breakdown = {}
        
        # 1. 格式奖励：检查是否包含 #### 标记
        if '####' in generated_text:
            reward += self.format_reward
            reward_breakdown['format'] = self.format_reward
        else:
            reward_breakdown['format'] = 0.0
        
        # 2. 解析生成的答案
        pred_value = parse_answer(generated_text)
        gt_value = parse_answer(ground_truth_answer)
        
        if pred_value is None:
            # 无法解析答案
            reward += self.no_answer_penalty
            reward_breakdown['correctness'] = self.no_answer_penalty
        elif gt_value is None:
            # 标准答案无法解析（数据问题）
            reward_breakdown['correctness'] = 0.0
        else:
            # 3. 正确性奖励
            if abs(pred_value - gt_value) < 1e-6:
                # 完全正确
                reward += self.correct_reward
                reward_breakdown['correctness'] = self.correct_reward
            elif gt_value != 0 and abs((pred_value - gt_value) / gt_value) <= self.tolerance:
                # 容差内正确
                reward += self.partial_reward
                reward_breakdown['correctness'] = self.partial_reward
            else:
                # 错误
                reward += self.wrong_penalty
                reward_breakdown['correctness'] = self.wrong_penalty
        
        if verbose:
            print(f"Question: {question[:50]}...")
            print(f"Generated: {generated_text[:100]}...")
            print(f"Predicted: {pred_value}, Ground Truth: {gt_value}")
            print(f"Reward Breakdown: {reward_breakdown}")
            print(f"Total Reward: {reward:.2f}")
            print("-" * 60)
        
        return reward
    
    def get_config(self) -> Dict:
        """返回奖励函数配置"""
        return {
            'correct_reward': self.correct_reward,
            'partial_reward': self.partial_reward,
            'format_reward': self.format_reward,
            'wrong_penalty': self.wrong_penalty,
            'no_answer_penalty': self.no_answer_penalty,
            'tolerance': self.tolerance
        }


def test_reward_function():
    """测试奖励函数"""
    print("=" * 60)
    print("Testing Reward Function")
    print("=" * 60)
    
    reward_fn = RewardFunction()
    
    test_cases = [
        # (question, generated, ground_truth, expected_reward_range)
        (
            "What is 2+2?",
            "Let me solve this.\nStep 1: Add 2 and 2.\n#### 4",
            "#### 4",
            (1.0, 1.2)  # correct + format
        ),
        (
            "What is 10*5?",
            "Step 1: Multiply.\n#### 50",
            "#### 50",
            (1.0, 1.2)
        ),
        (
            "What is 100/10?",
            "The answer is about 11",  # 容差内
            "#### 10",
            (0.2, 0.4)  # partial, no format
        ),
        (
            "What is 5+5?",
            "I think it's 20",  # 错误
            "#### 10",
            (-0.2, 0.0)  # wrong, no format
        ),
        (
            "What is 3*3?",
            "I don't know",  # 无答案
            "#### 9",
            (-0.3, -0.1)  # no answer penalty
        ),
    ]
    
    for question, generated, gt, (min_r, max_r) in test_cases:
        reward = reward_fn(question, generated, gt, verbose=False)
        status = "✓" if min_r <= reward <= max_r else "✗"
        print(f"{status} Q: {question[:30]:<30} | R: {reward:+.2f} | Expected: [{min_r:+.2f}, {max_r:+.2f}]")
    
    print("=" * 60)


# ============================================================================
# 4. 评估模块
# ============================================================================

def evaluate_model(
    model,
    tokenizer,
    test_data: List[Dict],
    max_samples: int = 50,
    verbose: bool = True
) -> Dict[str, float]:
    """
    评估模型性能（PyTorch GPU版本）
    
    改进点：
    - 更详细的指标
    - 错误分析
    - 进度显示
    
    Args:
        model: 待评估模型
        tokenizer: 分词器
        test_data: 测试数据
        max_samples: 最大评估样本数
        verbose: 是否显示详细信息
        
    Returns:
        评估指标字典
    """
    correct = 0
    partial = 0
    format_ok = 0
    total_length = 0
    failed_samples = []
    
    eval_samples = test_data[:max_samples]
    model.eval()
    
    if verbose:
        print(f"\n{'='*60}")
        print(f"Evaluating model on {len(eval_samples)} samples...")
        print(f"{'='*60}\n")
    
    with torch.no_grad():
        for i, ex in enumerate(eval_samples):
            try:
                question = ex['question']
                gt_answer = ex['answer']
                gt_value = parse_answer(gt_answer)
                
                # 构建提示
                prompt = format_gsm8k_example(ex)['prompt']
                
                # 生成答案
                inputs = tokenizer(prompt, return_tensors="pt", padding=True).to(device)
                output_ids = model.generate(
                    **inputs,
                    max_length=512,
                    do_sample=False,  # greedy for pass@1
                    pad_token_id=tokenizer.eos_token_id
                )
                
                generated_text = tokenizer.decode(
                    output_ids[0], 
                    skip_special_tokens=True
                )
                
                # 统计长度
                total_length += len(generated_text)
                
                # 检查格式
                if '####' in generated_text:
                    format_ok += 1
                
                # 检查正确性
                pred_value = parse_answer(generated_text)
                if pred_value is not None and gt_value is not None:
                    if abs(pred_value - gt_value) < 1e-6:
                        correct += 1
                    elif abs((pred_value - gt_value) / gt_value) <= 0.1:
                        partial += 1
                else:
                    failed_samples.append({
                        'question': question[:50],
                        'generated': generated_text[:100],
                        'reason': 'parsing_failed'
                    })
                
                if verbose and (i + 1) % 10 == 0:
                    print(f"Progress: {i+1}/{len(eval_samples)}")
                    
            except Exception as e:
                if verbose:
                    print(f"Error evaluating sample {i}: {e}")
                failed_samples.append({
                    'question': ex['question'][:50],
                    'reason': str(e)
                })
    
    # 计算指标
    n = len(eval_samples)
    metrics = {
        'pass_at_1': correct / n,
        'partial': partial / n,
        'format_acc': format_ok / n,
        'avg_length': total_length / n,
        'num_samples': n,
        'num_failed': len(failed_samples)
    }
    
    if verbose:
        print(f"\n{'='*60}")
        print("Evaluation Results:")
        print(f"{'='*60}")
        print(f"Pass@1 (Exact):     {metrics['pass_at_1']*100:.1f}%")
        print(f"Partial (±10%):     {metrics['partial']*100:.1f}%")
        print(f"Format Accuracy:    {metrics['format_acc']*100:.1f}%")
        print(f"Avg Output Length:  {metrics['avg_length']:.0f} chars")
        print(f"Failed Samples:     {metrics['num_failed']}")
        print(f"{'='*60}\n")
        
        if failed_samples and len(failed_samples) <= 5:
            print("Failed samples:")
            for fs in failed_samples:
                print(f"  - {fs}")
    
    return metrics


def compare_models(
    base_metrics: Dict,
    sft_metrics: Dict,
    grpo_metrics: Dict,
    save_path: str = 'performance_comparison.png'
):
    """
    对比三个阶段的模型性能并可视化
    
    Args:
        base_metrics: Base 模型指标
        sft_metrics: SFT 模型指标
        grpo_metrics: GRPO 模型指标
        save_path: 图表保存路径
    """
    import matplotlib.pyplot as plt
    
    metrics_names = ['pass_at_1', 'partial', 'format_acc']
    x = np.arange(len(metrics_names))
    width = 0.25
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    base_values = [base_metrics[m] for m in metrics_names]
    sft_values = [sft_metrics[m] for m in metrics_names]
    grpo_values = [grpo_metrics[m] for m in metrics_names]
    
    bars1 = ax.bar(x - width, base_values, width, label='Base Model', color='#FF6B6B')
    bars2 = ax.bar(x, sft_values, width, label='After SFT', color='#4ECDC4')
    bars3 = ax.bar(x + width, grpo_values, width, label='After GRPO', color='#45B7D1')
    
    ax.set_xlabel('Metrics', fontsize=12, fontweight='bold')
    ax.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax.set_title('Model Performance Comparison: Base vs SFT vs GRPO', 
                 fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(['Pass@1\n(Exact Match)', 'Partial\n(±10%)', 'Format\nAccuracy'])
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim(0, 1.0)
    
    # 添加数值标签
    def add_value_labels(bars):
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.1%}',
                   ha='center', va='bottom', fontsize=9)
    
    add_value_labels(bars1)
    add_value_labels(bars2)
    add_value_labels(bars3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ Performance comparison saved to: {save_path}")
    plt.show()


# ============================================================================
# 5. 配置管理模块
# ============================================================================

def save_training_config(
    config: Dict,
    save_path: str = 'training_config.json'
):
    """
    保存训练配置
    
    Args:
        config: 配置字典
        save_path: 保存路径
    """
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    print(f"✅ Training config saved to: {save_path}")


def create_full_config(
    model_name: str,
    lora_config: Dict,
    sft_config: Dict,
    grpo_config: Dict,
    reward_config: Dict
) -> Dict:
    """
    创建完整的训练配置
    
    Returns:
        完整配置字典
    """
    import datetime
    
    config = {
        'metadata': {
            'created_at': datetime.datetime.now().isoformat(),
            'model_name': model_name,
            'framework': 'PyTorch + CUDA',
            'hardware': 'GPU A100 40GB'
        },
        'lora': lora_config,
        'sft': sft_config,
        'grpo': grpo_config,
        'reward': reward_config
    }
    
    return config


# ============================================================================
# 6. 使用示例
# ============================================================================

if __name__ == "__main__":
    print("Tunix GSM8K Training - Improved Functions")
    print("=" * 60)
    
    # 测试答案解析
    test_cases = [
        ("Step 1: Calculate.\n#### 42", 42.0),
        ("The answer is #### 3.14", 3.14),
        ("Result: #### -5", -5.0),
    ]
    validate_answer_parsing(test_cases)
    
    print()
    
    # 测试奖励函数
    test_reward_function()
    
    print("\n✅ All tests completed!")
