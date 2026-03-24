import json
import os

def calculate_path_accuracy(json_file, target_paths):
    """
    计算特定路径下的准确率
    :param json_file: JSON 文件路径
    :param target_paths: 需要统计的路径关键字列表
    """
    if not os.path.exists(json_file):
        print(f"错误：找不到文件 {json_file}")
        return

    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    results = data.get('results', [])
    
    # 初始化统计字典
    stats = {path: {"total": 0, "correct": 0} for path in target_paths}

    for item in results:
        # 获取图片路径（取第一个路径）
        img_paths = item.get('meta', {}).get('image', [])
        if not img_paths:
            continue
        
        current_path = img_paths[0]
        eval_result = item.get('eval_result', "")

        # 匹配目标路径
        for target in target_paths:
            if target in current_path:
                stats[target]["total"] += 1
                if eval_result == "正确":
                    stats[target]["correct"] += 1

    # 打印结果
    print(f"{'路径关键字':<40} | {'总数':<6} | {'正确':<6} | {'准确率':<10}")
    print("-" * 75)
    
    for path, res in stats.items():
        total = res["total"]
        correct = res["correct"]
        accuracy = (correct / total * 100) if total > 0 else 0
        print(f"{path:<40} | {total:<6} | {correct:<6} | {accuracy:>8.2f}%")

if __name__ == "__main__":
    # 你的文件名
    FILE_NAME = "/root/ms-swift-main/evaluation/eval_output/qwen3.5_27b_train3.0_15epochs_r256_400steps_eval_val4.1.json"
    
    # 你想要查询的路径
    TARGETS = [
        "/root/autodl-tmp/yxh/BUSCoT/BUS-Lesion",
        "/root/autodl-tmp/binary/"
    ]

    calculate_path_accuracy(FILE_NAME, TARGETS)