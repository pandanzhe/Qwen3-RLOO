#!/usr/bin/env python3
"""
从本地 JSONL 文件加载 GSM8K 数据集

使用场景：
1. 手动下载了数据集文件
2. 服务器无法访问 Hugging Face
3. 需要离线训练

文件位置：
- 训练集: Data/gsm8k/train.jsonl
- 测试集: Data/gsm8k/test.jsonl

Usage:
    python GPU_train/load_local_gsm8k.py
"""

import os
import json
import re
from typing import Dict, List, Optional

# ============================================================================
# 配置
# ============================================================================

# 数据文件路径（相对于项目根目录）
TRAIN_FILE = 'Data/gsm8k/train.jsonl'
TEST_FILE = 'Data/gsm8k/test.jsonl'

# 预期数据量
EXPECTED_TRAIN_COUNT = 7473
EXPECTED_TEST_COUNT = 1319


# ============================================================================
# 数据加载函数
# ============================================================================

def load_jsonl(file_path: str) -> List[Dict]:
    """
    加载 JSONL 文件
    
    Args:
        file_path: JSONL 文件路径
        
    Returns:
        数据列表
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")
    
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            try:
                item = json.loads(line.strip())
                data.append(item)
            except json.JSONDecodeError as e:
                print(f"⚠️  第 {line_num} 行解析失败: {e}")
                continue
    
    return data


def format_gsm8k_example(example: Dict) -> Dict:
    """
    格式化单个 GSM8K 样本
    
    Args:
        example: 原始样本（包含 question 和 answer）
        
    Returns:
        格式化后的样本（包含 prompt, target, question）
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


# ============================================================================
# 数据验证函数
# ============================================================================

def verify_data(data: List[Dict], expected_count: int = None, data_type: str = "数据") -> bool:
    """
    验证数据完整性
    
    Args:
        data: 数据列表
        expected_count: 预期数据量
        data_type: 数据类型（用于显示）
        
    Returns:
        是否验证通过
    """
    print(f"\n验证{data_type}...")
    
    # 检查数据量
    actual_count = len(data)
    print(f"  数据量: {actual_count:,} 条")
    
    if expected_count and actual_count != expected_count:
        print(f"  ⚠️  预期 {expected_count:,} 条，实际 {actual_count:,} 条")
    
    # 检查数据格式
    if actual_count == 0:
        print(f"  ❌ 数据为空")
        return False
    
    # 检查前几条数据
    issues = 0
    for i, item in enumerate(data[:10]):
        if 'question' not in item:
            print(f"  ⚠️  第 {i+1} 条缺少 'question' 字段")
            issues += 1
        if 'answer' not in item:
            print(f"  ⚠️  第 {i+1} 条缺少 'answer' 字段")
            issues += 1
    
    if issues > 0:
        print(f"  ⚠️  发现 {issues} 个格式问题")
        return False
    
    print(f"  ✓ 格式验证通过")
    return True


# ============================================================================
# 主加载函数
# ============================================================================

def load_gsm8k_local(
    train_file: str = TRAIN_FILE,
    test_file: str = TEST_FILE,
    train_limit: Optional[int] = None,
    test_limit: Optional[int] = None,
    verify: bool = True
):
    """
    从本地文件加载 GSM8K 数据集
    
    Args:
        train_file: 训练集文件路径
        test_file: 测试集文件路径
        train_limit: 训练集数量限制（None 表示全部）
        test_limit: 测试集数量限制（None 表示全部）
        verify: 是否验证数据
        
    Returns:
        (train_data, test_data, formatted_train, formatted_test)
    """
    print("="*80)
    print("📦 从本地加载 GSM8K 数据集")
    print("="*80)
    
    # 加载训练集
    print(f"\n加载训练集: {train_file}")
    try:
        train_data = load_jsonl(train_file)
        print(f"✓ 训练集加载成功: {len(train_data):,} 条")
    except Exception as e:
        print(f"❌ 训练集加载失败: {e}")
        return None, None, None, None
    
    # 加载测试集
    print(f"\n加载测试集: {test_file}")
    try:
        test_data = load_jsonl(test_file)
        print(f"✓ 测试集加载成功: {len(test_data):,} 条")
    except Exception as e:
        print(f"❌ 测试集加载失败: {e}")
        return None, None, None, None
    
    # 验证数据
    if verify:
        train_ok = verify_data(train_data, EXPECTED_TRAIN_COUNT, "训练集")
        test_ok = verify_data(test_data, EXPECTED_TEST_COUNT, "测试集")
        
        if not (train_ok and test_ok):
            print("\n⚠️  数据验证未通过，但仍可继续使用")
    
    # 应用数量限制
    if train_limit:
        train_data = train_data[:train_limit]
        print(f"\n✂️  训练集限制为: {len(train_data):,} 条")
    
    if test_limit:
        test_data = test_data[:test_limit]
        print(f"✂️  测试集限制为: {len(test_data):,} 条")
    
    # 格式化数据
    print(f"\n格式化数据...")
    formatted_train = [format_gsm8k_example(ex) for ex in train_data]
    formatted_test = [format_gsm8k_example(ex) for ex in test_data]
    print(f"✓ 格式化完成")
    
    # 显示示例
    print(f"\n" + "="*80)
    print("📝 数据示例")
    print("="*80)
    if len(formatted_train) > 0:
        example = formatted_train[0]
        print(f"\nQuestion: {example['question'][:100]}...")
        print(f"Prompt 长度: {len(example['prompt'])} 字符")
        print(f"Target 长度: {len(example['target'])} 字符")
        
        # 尝试解析答案
        answer_value = parse_answer(example['target'])
        if answer_value is not None:
            print(f"答案数值: {answer_value}")
    
    print("\n" + "="*80)
    print("✅ 数据加载完成！")
    print("="*80)
    print(f"\n返回数据:")
    print(f"  - train_data: 原始训练数据 ({len(train_data):,} 条)")
    print(f"  - test_data: 原始测试数据 ({len(test_data):,} 条)")
    print(f"  - formatted_train: 格式化训练数据 ({len(formatted_train):,} 条)")
    print(f"  - formatted_test: 格式化测试数据 ({len(formatted_test):,} 条)")
    
    return train_data, test_data, formatted_train, formatted_test


# ============================================================================
# 使用 Hugging Face datasets 库加载（推荐）
# ============================================================================

def load_gsm8k_with_datasets(
    train_file: str = TRAIN_FILE,
    test_file: str = TEST_FILE
):
    """
    使用 Hugging Face datasets 库从本地加载
    
    这种方式的优势：
    1. 与在线加载的接口一致
    2. 支持数据集的各种操作（map, filter, select 等）
    3. 可以无缝切换到在线加载
    
    Args:
        train_file: 训练集文件路径
        test_file: 测试集文件路径
        
    Returns:
        datasets.DatasetDict
    """
    from datasets import load_dataset
    
    print("="*80)
    print("📦 使用 datasets 库从本地加载 GSM8K")
    print("="*80)
    
    try:
        dataset = load_dataset('json', data_files={
            'train': train_file,
            'test': test_file
        })
        
        print(f"\n✅ 加载成功！")
        print(f"   训练集: {len(dataset['train']):,} 条")
        print(f"   测试集: {len(dataset['test']):,} 条")
        
        return dataset
        
    except Exception as e:
        print(f"\n❌ 加载失败: {e}")
        return None


# ============================================================================
# 主函数
# ============================================================================

if __name__ == '__main__':
    import sys
    
    print("\n" + "="*80)
    print("GSM8K 本地数据加载工具")
    print("="*80)
    
    # 检查文件是否存在
    print("\n检查文件...")
    train_exists = os.path.exists(TRAIN_FILE)
    test_exists = os.path.exists(TEST_FILE)
    
    print(f"  训练集 ({TRAIN_FILE}): {'✓ 存在' if train_exists else '✗ 不存在'}")
    print(f"  测试集 ({TEST_FILE}): {'✓ 存在' if test_exists else '✗ 不存在'}")
    
    if not (train_exists and test_exists):
        print("\n" + "="*80)
        print("❌ 数据文件不存在！")
        print("="*80)
        print("\n请按照以下步骤操作：")
        print("\n1. 下载数据文件：")
        print("   训练集: https://hf-mirror.com/datasets/openai/gsm8k/resolve/main/main/train.jsonl")
        print("   测试集: https://hf-mirror.com/datasets/openai/gsm8k/resolve/main/main/test.jsonl")
        print("\n2. 创建目录：")
        print("   mkdir -p Data/gsm8k")
        print("\n3. 将文件放到：")
        print(f"   {TRAIN_FILE}")
        print(f"   {TEST_FILE}")
        print("\n详细说明请查看: GPU_train/MANUAL_DOWNLOAD_GUIDE.md")
        print("\n" + "="*80)
        sys.exit(1)
    
    # 方法 1: 使用自定义加载函数
    print("\n" + "="*80)
    print("方法 1: 使用自定义加载函数")
    print("="*80)
    
    train_data, test_data, formatted_train, formatted_test = load_gsm8k_local(
        train_limit=None,  # None 表示加载全部
        test_limit=None,
        verify=True
    )
    
    # 方法 2: 使用 datasets 库
    print("\n" + "="*80)
    print("方法 2: 使用 Hugging Face datasets 库")
    print("="*80)
    
    try:
        dataset = load_gsm8k_with_datasets()
        if dataset:
            print("\n可以像在线加载一样使用：")
            print("  train_data = dataset['train']")
            print("  test_data = dataset['test']")
    except ImportError:
        print("\n⚠️  未安装 datasets 库")
        print("   安装: pip install datasets")
    
    print("\n" + "="*80)
    print("✅ 演示完成！")
    print("="*80)
    print("\n在你的代码中使用：")
    print("```python")
    print("from GPU_train.load_local_gsm8k import load_gsm8k_local")
    print("")
    print("train_data, test_data, formatted_train, formatted_test = load_gsm8k_local()")
    print("```")
    print("\n" + "="*80)
