import argparse
import json
import math
import os
import sys
import tempfile
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import torch
from peft import PeftModel
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from swift import get_model_processor, get_template
from swift.infer_engine import TransformersEngine, InferRequest, RequestConfig


BENIGN = "良性"
MALIGNANT = "恶性"


def improved_eval(output_text: Optional[str]) -> Optional[str]:
    """从模型输出中解析最终结论：良性 / 恶性 / None。

    逻辑直接参考 Qwen3-VL-main/evaluation/02_binary/eval_3.5_auc.py 中的实现，
    只保留与文本解析相关的部分。
    """
    import re

    if output_text is None:
        text = ""
    else:
        text = str(output_text).strip()

    # 1) 优先匹配加粗结论 **良性** / **恶性** 且唯一
    bold_results = re.findall(r"\*\*(良性|恶性)\*\*", text)
    if bold_results:
        uniq = set(bold_results)
        if len(uniq) == 1:
            return bold_results[0]

    # 2) 尝试从最后一行总结句中抽取
    lines = text.split("\n")
    last_line = lines[-1].strip() if lines else ""
    if "综上所述，判断为良性" in last_line:
        return BENIGN
    if "综上所述，判断为恶性" in last_line:
        return MALIGNANT

    # 3) 常见中文诊断表达
    summary_patterns = [
        r"(诊断为|判断为|考虑为|综合判断[，,、]?(更)?偏向于|更倾向于)\s*(良性|恶性)",
        r"(良性|恶性)\s*(肿瘤|病变|病灶)",
        r"结论[：:]\s*(良性|恶性)",
    ]
    for pat in summary_patterns:
        m = re.search(pat, text)
        if m:
            label = m.groups()[-1]
            if label in (BENIGN, MALIGNANT):
                return label

    # 4) 若第一句或最后一句中仅出现「良性」或「恶性」之一，则按该句判定
    non_empty_lines = [ln.strip() for ln in lines if ln.strip()]
    cand_lines: List[str] = []
    if non_empty_lines:
        cand_lines.append(non_empty_lines[0])
        if len(non_empty_lines) > 1:
            cand_lines.append(non_empty_lines[-1])

    for ln in cand_lines:
        has_benign = BENIGN in ln
        has_malignant = MALIGNANT in ln
        if has_benign and not has_malignant:
            return BENIGN
        if has_malignant and not has_benign:
            return MALIGNANT

    return None


def compute_eval_result(gt: str, pred_raw: Optional[str]) -> str:
    """根据 GT 与原始模型输出判断 正确 / 错误 / 无效。"""
    pred = improved_eval(pred_raw)
    if pred is None:
        return "无效"
    return "正确" if pred == gt else "错误"


def get_gt_from_image_paths(image_list: List[str]) -> str:
    """从图片路径中推断 GT（与 eval_3.5_auc.py 一致的策略）。"""
    for path in image_list:
        if BENIGN in path and MALIGNANT not in path:
            return BENIGN
        if MALIGNANT in path and BENIGN not in path:
            return MALIGNANT

    for path in image_list:
        idx_b = path.find(BENIGN)
        idx_m = path.find(MALIGNANT)
        if idx_b != -1 and idx_m != -1:
            return BENIGN if idx_b <= idx_m else MALIGNANT
    return BENIGN


def get_gt_from_conversations_item(item: Dict[str, Any]) -> str:
    """从 JSON 样本中的 conversations 里 gpt 的 value 提取 GT。"""
    convs = item.get("conversations", []) or []
    gpt_value = None
    for conv in reversed(convs):
        if conv.get("from") in ("gpt", "assistant"):
            gpt_value = conv.get("value", "")
            break
    if gpt_value:
        text = str(gpt_value).strip()
        has_benign = BENIGN in text
        has_malignant = MALIGNANT in text
        if has_malignant and not has_benign:
            return MALIGNANT
        if has_benign and not has_malignant:
            return BENIGN
    return get_gt_from_image_paths(item.get("image", []))


def get_gt_from_messages_parquet(messages: List[Dict[str, Any]]) -> Optional[str]:
    """从 parquet 样本的 messages 中提取 GT，返回 良性/恶性 或 None。"""
    # 最后一个 assistant/gpt 的 content
    gpt_text = None
    for msg in reversed(messages):
        role = msg.get("role")
        if role in ("assistant", "gpt"):
            gpt_text = msg.get("content", "")
            break
    if not gpt_text:
        return None
    text = str(gpt_text).strip()
    has_benign = BENIGN in text
    has_malignant = MALIGNANT in text
    if has_malignant and not has_benign:
        return MALIGNANT
    if has_benign and not has_malignant:
        return BENIGN
    return None


def build_messages_from_json_item(item: Dict[str, Any], image_root: str) -> List[Dict[str, Any]]:
    """将 val4.1_536.json 样本转换为 ms-swift 多模态 messages。"""
    import re
    image_list = item.get("image", [])
    question = item["conversations"][0]["value"]
    question = re.sub(r"<image>\s*", "", question)

    content: List[Dict[str, Any]] = []
    for rel_path in image_list:
        abs_path = rel_path
        if not os.path.isabs(abs_path):
            abs_path = os.path.join(image_root, rel_path)
        content.append({"type": "image", "image": abs_path})
    content.append({"type": "text", "text": question})
    return [{"role": "user", "content": content}]


def build_messages_from_parquet_row(
    row: pd.Series, tmp_dir: str
) -> Tuple[List[Dict[str, Any]], Optional[str], List[str]]:
    """将 parquet 行转换为 ms-swift 多模态 messages。

    返回: (messages, gt_label, image_paths)
    - gt_label 可能为 None（无法解析时）。
    """
    import re
    sample_id = row.get("id", None)
    messages_field = row.get("messages")
    images_field = row.get("images")

    # 解析 messages: 期望为 list[dict]，否则尝试 json 反序列化或安全转换
    if isinstance(messages_field, str):
        # 字符串：优先按 JSON 反序列化
        try:
            messages_list = json.loads(messages_field)
        except Exception:
            messages_list = []
    elif isinstance(messages_field, (list, tuple)):
        messages_list = list(messages_field)
    elif isinstance(messages_field, np.ndarray):
        # numpy 数组不能直接做布尔判断，这里显式转成 list
        messages_list = messages_field.tolist()
    else:
        # 其它类型（包括 None、标量等）一律视为无有效 messages
        messages_list = []

    if not isinstance(messages_list, list):
        messages_list = []

    # user 提示：最后一个 role == user 的 content
    user_text = ""
    for msg in reversed(messages_list):
        if msg.get("role") == "user":
            user_text = str(msg.get("content", ""))
            break
    user_text = re.sub(r"<image>\s*", "", user_text)
    # 将二进制图片写入临时文件
    # parquet 中 images 可能是 list<struct<bytes: binary, path: string>>，转成 pandas 后为 list of dict
    image_paths: List[str] = []
    if images_field is not None:
        if isinstance(images_field, (list, tuple, np.ndarray)):
            iterable = images_field
        else:
            iterable = [images_field]
        for idx, item in enumerate(iterable):
            if item is None:
                continue
            img_bytes = None
            if isinstance(item, (bytes, bytearray, memoryview)):
                img_bytes = item
            elif isinstance(item, dict) and "bytes" in item:
                img_bytes = item["bytes"]
            elif hasattr(item, "get") and item.get("bytes") is not None:
                img_bytes = item["bytes"]
            elif hasattr(item, "as_py"):  # pyarrow StructScalar
                d = item.as_py()
                img_bytes = d.get("bytes") if isinstance(d, dict) else None
            if img_bytes is None:
                continue
            try:
                if isinstance(img_bytes, memoryview):
                    img_bytes = img_bytes.tobytes()
                filename = f"{sample_id}_{idx}.png" if sample_id is not None else f"sample_{idx}.png"
                abs_path = os.path.join(tmp_dir, filename)
                with open(abs_path, "wb") as f:
                    f.write(img_bytes)
                image_paths.append(abs_path)
            except Exception:
                continue

    content: List[Dict[str, Any]] = []
    for path in image_paths:
        content.append({"type": "image", "image": path})
    content.append({"type": "text", "text": user_text})
    messages = [{"role": "user", "content": content}]

    gt = get_gt_from_messages_parquet(messages_list)
    return messages, gt, image_paths


@dataclass
class Sample:
    messages: List[Dict[str, Any]]
    gt: Optional[str]
    meta: Dict[str, Any]


def _get_label_token_ids(tokenizer) -> Tuple[Optional[int], Optional[int]]:
    """根据 tokenizer 获取「良性」「恶性」对应的单个 token id。

    若编码结果包含多个 token，则返回 (None, None)，后续退化为基于离散标签的 AUC。
    逻辑参考 eval_3.5_auc.py。
    """
    try:
        benign_ids = tokenizer.encode(BENIGN, add_special_tokens=False)
        malignant_ids = tokenizer.encode(MALIGNANT, add_special_tokens=False)
    except Exception as e:
        print(
            f"Warning: failed to encode label tokens for AUC, fallback to discrete AUC: {e}",
            file=sys.stderr,
        )
        return None, None

    if len(benign_ids) != 1 or len(malignant_ids) != 1:
        print(
            "Warning: label words are not single-token "
            f"(len(良性)={len(benign_ids)}, len(恶性)={len(malignant_ids)}); "
            "fallback to discrete AUC.",
            file=sys.stderr,
        )
        return None, None

    return benign_ids[0], malignant_ids[0]


def compute_malignant_prob_from_logits(
    model,
    processor,
    messages: List[Dict[str, Any]],
    benign_token_id: Optional[int],
    malignant_token_id: Optional[int],
) -> Optional[float]:
    """基于 logits 计算单条样本的恶性概率 p(恶性)。

    逻辑参考 Qwen3-VL-main/eval_auc.py 中的 compute_malignant_prob_from_logits。
    """
    if benign_token_id is None or malignant_token_id is None:
        return None

    from qwen_vl_utils import process_vision_info

    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )

    # 将 inputs 尽量移动到与模型相同的设备
    device = getattr(model, "device", None)
    if device is not None:
        try:
            inputs = inputs.to(device)
        except Exception:
            pass

    with torch.no_grad():
        outputs = model(**inputs, return_dict=True)
    logits = outputs.logits  # [batch, seq_len, vocab_size]
    last_logits = logits[:, -1, :][0]  # [vocab_size]

    selected = torch.stack(
        [last_logits[benign_token_id], last_logits[malignant_token_id]], dim=0
    )
    probs = torch.softmax(selected, dim=0)
    p_malignant = float(probs[1].item())
    return p_malignant


def load_ms_swift_engine(
    model_name_or_path: str, adapter_dir: Optional[str] = None, enable_thinking: bool = False
):
    """加载 ms-swift 模型与推理引擎，并返回引擎、模型、tokenizer 与 processor。

    - model_name_or_path：与 `swift infer --model` 一致，可以是 HuggingFace 名称或 ms-swift 全参 ckpt 目录。
    - adapter_dir：可选，若提供则按 LoRA/PEFT 方式加载适配器；否则视为全参数模型推理。
    """
    # 与 `swift infer --model ... --infer_backend transformers` 一致，由 ms-swift 内部根据路径自动选择 backend
    model, processor = get_model_processor(model_name_or_path)
    if adapter_dir:
        model = PeftModel.from_pretrained(model, adapter_dir)
    template = get_template(processor, enable_thinking=enable_thinking)
    # 使用 TransformersEngine 作为具体推理后端（实现了 infer_async）
    engine = TransformersEngine(model, template=template)

    tokenizer = getattr(processor, "tokenizer", None) or processor
    return engine, model, tokenizer, processor


def run_ms_swift_infer_batch(
    engine: TransformersEngine,
    batch_messages: List[List[Dict[str, Any]]],
    max_new_tokens: int,
) -> List[str]:
    """使用 ms-swift TransformersEngine 对一批样本进行推理，返回每条的文本输出。

    目前评估逻辑已按样本逐条调用该函数（batch_size=1），保留批量接口仅为兼容性。
    """
    infer_requests = []
    for messages in batch_messages:
        infer_requests.append(
            InferRequest(
                messages=messages,
            )
        )
    request_config = RequestConfig(max_tokens=max_new_tokens, temperature=0, stream=False)
    resp_list = engine.infer(infer_requests, request_config=request_config)
    outputs: List[str] = []
    for resp in resp_list:
        if resp is None or isinstance(resp, Exception):
            outputs.append("")
            continue
        try:
            content = resp.choices[0].message.content
        except Exception:
            content = ""
        outputs.append(content or "")
    return outputs


def _safe_div(a: float, b: float) -> float:
    return a / b if b else 0.0


def evaluate_samples(
    samples: List[Sample],
    engine: TransformersEngine,
    max_new_tokens: int,
    output_file: str,
    get_malignant_prob: Optional[
        Callable[[List[Dict[str, Any]]], Optional[float]]
    ] = None,
) -> None:
    """核心评估循环：推理 + 指标统计 + 写结果 JSON（逐样本推理，无显式 batch_size）。"""
    total = len(samples)
    results: List[Dict[str, Any]] = []
    n_correct = 0
    n_error = 0
    n_invalid = 0
    cm = {
        "benign": {"pred_benign": 0, "pred_malignant": 0},
        "malignant": {"pred_benign": 0, "pred_malignant": 0},
    }
    y_true_auc: List[int] = []
    y_score_auc: List[float] = []

    for idx, s in enumerate(tqdm(samples, desc="Evaluating samples")):
        # 逐样本推理
        batch_outputs = run_ms_swift_infer_batch(
            engine, [s.messages], max_new_tokens=max_new_tokens
        )
        raw_output = batch_outputs[0] if batch_outputs else ""

        # 基于 logits 计算恶性概率（若可用）
        malignant_prob: Optional[float] = None
        if get_malignant_prob is not None:
            try:
                malignant_prob = get_malignant_prob(s.messages)
            except Exception as e:
                print(
                    f"Warning: malignant prob failed at sample index {idx}, "
                    f"fallback to discrete AUC. err={e}",
                    file=sys.stderr,
                )
                malignant_prob = None

        gt = s.gt
        if gt is None:
            # 无 GT 的样本：只记录结果，不计入混淆矩阵和 AUC
            eval_result = "无效"
            n_invalid += 1
            pred_label = improved_eval(raw_output)
        else:
            pred_label = improved_eval(raw_output)
            eval_result = compute_eval_result(gt, raw_output)
            if eval_result == "无效":
                n_invalid += 1
            elif eval_result == "正确":
                n_correct += 1
            else:
                n_error += 1

            if pred_label is not None:
                if gt == BENIGN:
                    row = cm["benign"]
                elif gt == MALIGNANT:
                    row = cm["malignant"]
                else:
                    row = None

                if row is not None:
                    if pred_label == BENIGN:
                        row["pred_benign"] += 1
                    else:
                        row["pred_malignant"] += 1
                y_true_auc.append(1 if gt == MALIGNANT else 0)
                # 若能从 logits 计算恶性概率，则优先使用；否则退化为离散 0/1
                if malignant_prob is not None:
                    y_score_auc.append(float(malignant_prob))
                else:
                    y_score_auc.append(1.0 if pred_label == MALIGNANT else 0.0)

        out_item = {
            "meta": s.meta,
            "output": raw_output,
            "eval_result": eval_result,
        }
        results.append(out_item)

    total_res = len(results)
    n_valid = n_correct + n_error
    valid_rate = _safe_div(n_valid, total_res)

    tp_benign = cm["benign"]["pred_benign"]
    fn_benign = cm["benign"]["pred_malignant"]
    fp_benign = cm["malignant"]["pred_benign"]
    tn_benign = cm["malignant"]["pred_malignant"]

    tp_malignant = cm["malignant"]["pred_malignant"]
    fn_malignant = cm["malignant"]["pred_benign"]
    fp_malignant = cm["benign"]["pred_malignant"]

    accuracy = _safe_div(n_correct, n_valid)

    pred_benign_total = tp_benign + fp_benign
    pred_malignant_total = tp_malignant + fp_malignant
    precision_benign = _safe_div(tp_benign, pred_benign_total)
    precision_malignant = _safe_div(tp_malignant, pred_malignant_total)

    gt_benign_total = tp_benign + fn_benign
    gt_malignant_total = tp_malignant + fn_malignant
    recall_benign = _safe_div(tp_benign, gt_benign_total)
    recall_malignant = _safe_div(tp_malignant, gt_malignant_total)

    f1_benign = _safe_div(2 * precision_benign * recall_benign, precision_benign + recall_benign)
    f1_malignant = _safe_div(
        2 * precision_malignant * recall_malignant, precision_malignant + recall_malignant
    )
    f1_macro = (f1_benign + f1_malignant) / 2.0

    auc_roc = 0.0
    if len(y_true_auc) > 0 and len(set(y_true_auc)) == 2:
        try:
            auc_roc = roc_auc_score(y_true_auc, y_score_auc)
        except Exception:
            auc_roc = 0.0

    metrics = {
        "total": total_res,
        "valid": n_valid,
        "invalid": n_invalid,
        "valid_rate": round(valid_rate, 6),
        "correct": n_correct,
        "error": n_error,
        "accuracy": round(accuracy, 6),
        "precision": {
            "良性": round(precision_benign, 6),
            "恶性": round(precision_malignant, 6),
        },
        "recall": {
            "良性": round(recall_benign, 6),
            "恶性": round(recall_malignant, 6),
        },
        "f1_score": {
            "良性": round(f1_benign, 6),
            "恶性": round(f1_malignant, 6),
            "macro_avg": round(f1_macro, 6),
        },
        "auc_roc_恶性为正类": round(auc_roc, 6),
        "confusion_matrix": cm,
    }

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(
            {
                "metrics": metrics,
                "results": results,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print("=" * 60)
    print(f"Total: {total_res}, Valid: {n_valid}, Invalid: {n_invalid}")
    print(f"Valid rate (有效率): {valid_rate:.4f}")
    print(f"Correct: {n_correct}, Error: {n_error} (among valid)")
    print(f"Accuracy: {accuracy:.4f} (over valid samples only)")
    print("Precision (预测为该类时，实际也是该类):")
    print(f"  良性: {precision_benign:.4f},  恶性: {precision_malignant:.4f}")
    print("Recall (真实为该类时，被预测为该类):")
    print(f"  良性: {recall_benign:.4f},  恶性: {recall_malignant:.4f}")
    print("F1-score:")
    print(f"  良性: {f1_benign:.4f},  恶性: {f1_malignant:.4f},  macro_avg: {f1_macro:.4f}")
    print("Confusion matrix (rows: GT, cols: Pred)")
    print("             pred_良性  pred_恶性")
    print(
        f"gt_良性   {cm['benign']['pred_benign']:10d}"
        f"{cm['benign']['pred_malignant']:10d}"
    )
    print(
        f"gt_恶性   {cm['malignant']['pred_benign']:10d}"
        f"{cm['malignant']['pred_malignant']:10d}"
    )
    print(f"Output written to {output_file}")


def load_json_dataset(path: str, image_root: str, max_samples: Optional[int] = None) -> List[Sample]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        data = [data]
    if max_samples is not None:
        data = data[: max_samples]

    samples: List[Sample] = []
    for item in data:
        messages = build_messages_from_json_item(item, image_root=image_root)
        gt = get_gt_from_conversations_item(item)
        meta = {
            "image": item.get("image", []),
            "conversations": item.get("conversations", []),
            "id": item.get("id", None),
        }
        samples.append(Sample(messages=messages, gt=gt, meta=meta))
    return samples


def _arrow_scalar_to_python(val: Any) -> Any:
    """将 PyArrow 标量/数组转为 Python 原生类型，避免 to_pandas 的 ExtensionArray 报错。"""
    if val is None:
        return None
    if hasattr(val, "as_py"):
        return val.as_py()
    return val


def load_parquet_dataset(path: str, max_samples: Optional[int] = None) -> Tuple[List[Sample], str]:
    # 仅用 PyArrow 读表并逐行转为 Python dict，不调用 to_pandas，避免 list<struct<...>> 等列转换报错
    table = pa.parquet.read_table(path)
    n_rows = table.num_rows
    if max_samples is not None:
        n_rows = min(n_rows, max_samples)

    tmp_dir = tempfile.mkdtemp(prefix="ms_swift_eval_imgs_")
    samples: List[Sample] = []
    for i in range(n_rows):
        row = {
            name: _arrow_scalar_to_python(table.column(name)[i])
            for name in table.column_names
        }
        messages, gt, image_paths = build_messages_from_parquet_row(row, tmp_dir=tmp_dir)
        meta = {
            "id": row.get("id", None),
            "image_paths": image_paths,
        }
        samples.append(Sample(messages=messages, gt=gt, meta=meta))
    return samples, tmp_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ms-swift 二分类评估脚本（良性/恶性）")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="模型名称或路径（与 `swift infer --model` 一致，例如 Qwen/Qwen2.5-7B-Instruct 或 ms-swift 全参 ckpt 目录）",
    )
    parser.add_argument(
        "--adapter_dir",
        type=str,
        default=None,
        help="可选：ms-swift 训练输出的 LoRA checkpoint 目录（若不传则按全参数模型方式加载）",
    )
    parser.add_argument(
        "--data_path",
        type=str,
        required=True,
        help="评估数据路径 1，支持 JSON 或 Parquet",
    )
    parser.add_argument(
        "--data_type",
        type=str,
        choices=["json", "parquet"],
        default=None,
        help="数据类型 1；不指定时根据文件后缀自动推断",
    )
    parser.add_argument(
        "--image_root",
        type=str,
        default="",
        help="仅 JSON 模式使用：数据集 1 的图片根目录，用于拼接相对路径",
    )
    parser.add_argument(
        "--data_path2",
        type=str,
        default=None,
        help="可选：评估数据路径 2，支持 JSON 或 Parquet",
    )
    parser.add_argument(
        "--data_type2",
        type=str,
        choices=["json", "parquet"],
        default=None,
        help="可选：数据类型 2；不指定时根据文件后缀自动推断",
    )
    parser.add_argument(
        "--image_root2",
        type=str,
        default="",
        help="仅 JSON 模式使用：数据集 2 的图片根目录，用于拼接相对路径",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        required=True,
        help="评估结果输出 JSON 路径",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="限制评估条数，用于快速试跑",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=512,
        help="生成最大 token 数",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # 根据后缀推断数据类型的辅助函数
    def infer_data_type(path: str, explicit_type: Optional[str]) -> str:
        if explicit_type is not None:
            return explicit_type
        if path.endswith(".json"):
            return "json"
        if path.endswith(".parquet"):
            return "parquet"
        raise ValueError(
            f"无法根据后缀推断数据类型：{path}，请通过 --data_type/--data_type2 显式指定 json/parquet"
        )

    data_type1 = infer_data_type(args.data_path, args.data_type)
    data_type2: Optional[str] = None
    if args.data_path2 is not None:
        data_type2 = infer_data_type(args.data_path2, args.data_type2)

    # 加载模型与推理引擎（与 `swift infer --model ... --infer_backend transformers` 一致）
    engine, model, tokenizer, processor = load_ms_swift_engine(
        args.model, args.adapter_dir, enable_thinking=False
    )

    benign_token_id, malignant_token_id = _get_label_token_ids(tokenizer)
    if benign_token_id is not None and malignant_token_id is not None:

        def _get_malignant_prob(
            messages: List[Dict[str, Any]],
        ) -> Optional[float]:
            return compute_malignant_prob_from_logits(
                model,
                processor,
                messages,
                benign_token_id,
                malignant_token_id,
            )

        get_malignant_prob = _get_malignant_prob
    else:
        get_malignant_prob = None

    # 读取一或两个数据集，并合并为一个样本列表，最终计算总指标
    tmp_dirs: List[str] = []
    try:
        all_samples: List[Sample] = []

        # 数据集 1
        if data_type1 == "json":
            if not args.image_root:
                raise ValueError(
                    "--image_root 在 JSON 模式下必填，用于拼接数据集 1 的图片路径"
                )
            samples1 = load_json_dataset(
                args.data_path,
                image_root=args.image_root,
                max_samples=args.max_samples,
            )
        else:
            samples1, tmp_dir1 = load_parquet_dataset(
                args.data_path, max_samples=args.max_samples
            )
            tmp_dirs.append(tmp_dir1)
        for s in samples1:
            s.meta.setdefault("dataset", "dataset1")
        all_samples.extend(samples1)

        # 数据集 2（可选）
        if args.data_path2 is not None:
            if data_type2 == "json":
                if not args.image_root2:
                    raise ValueError(
                        "--image_root2 在 JSON 模式下必填，用于拼接数据集 2 的图片路径"
                    )
                samples2 = load_json_dataset(
                    args.data_path2,
                    image_root=args.image_root2,
                    max_samples=args.max_samples,
                )
            else:
                samples2, tmp_dir2 = load_parquet_dataset(
                    args.data_path2, max_samples=args.max_samples
                )
                tmp_dirs.append(tmp_dir2)
            for s in samples2:
                s.meta.setdefault("dataset", "dataset2")
            all_samples.extend(samples2)

        if not all_samples:
            print("Warning: no samples loaded, nothing to evaluate.", file=sys.stderr)
            return

        evaluate_samples(
            samples=all_samples,
            engine=engine,
            max_new_tokens=args.max_new_tokens,
            output_file=args.output_file,
            get_malignant_prob=get_malignant_prob,
        )
    finally:
        # parquet 临时图片目录由用户根据需要手动清理；这里不强制删除以便调试
        if tmp_dirs:
            print("Parquet images saved under temp dirs:")
            for d in tmp_dirs:
                print(f"  {d}")


if __name__ == "__main__":
    main()

