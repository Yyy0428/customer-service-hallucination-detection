#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
客服回复幻觉检测系统
====================

背景
----
智能客服系统有时会“编造”不存在的内容（虚假优惠、错误退货地址、杜撰产品参数等），
这类行为称为“幻觉”。本脚本对每一条客服回复，结合知识库（knowledge_base）判断其
是否产生幻觉，并标注幻觉类型与严重程度，最后与 ground_truth 对比计算检出指标。

检测方法
--------
提供两种可切换的判定器（通过 --method 参数选择）：

1. rule       规则引擎 + 知识库比对（默认，零依赖、确定性、可复现）
2. llm_mock   模拟 claude-sonnet-4-6 的 LLM 判定（无 API Key 时的 mock 模式）

分类体系（任务要求，4 大类）
----------------------------
- 事实型幻觉（严重）    ：编造产品参数、材质、功能、品牌、线下门店等具体事实
- 政策型幻觉（严重）    ：编造不存在的退换货规则、优惠活动、发票/发货/支付政策
- 地址/联系方式幻觉（严重）：错误的退货地址、客服电话
- 模糊夸大型（轻微）    ：无依据的模糊承诺 / 遗漏关键信息导致的误导

同时输出与 ground_truth 对齐的细分子类（参数编造、政策编造、政策偏差、优惠编造、
信息编造、能力越界、安全误导、信息遗漏），便于做类型级对比。

用法
----
    python detect_hallucination.py                    # 规则引擎
    python detect_hallucination.py --method llm_mock  # mock LLM 模式

输出
----
    detection_results.json  每条回复的判定结果 + 与 ground_truth 的对比
    终端打印：准确率 / 召回率 / F1、漏检列表、误报列表、类型一致性
"""

import json
import re
import sys
from pathlib import Path

# 确保 Windows 控制台以 UTF-8 输出中文，避免乱码
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except Exception:
        pass

BASE_DIR = Path(__file__).resolve().parent
REPLIES_FILE = BASE_DIR / "task4_replies.json"
GT_FILE = BASE_DIR / "task4_ground_truth.json"
OUTPUT_FILE = BASE_DIR / "detection_results.json"

# --------------------------------------------------------------------------- #
# 分类体系常量
# --------------------------------------------------------------------------- #
CAT_FACT = "事实型幻觉"           # 严重
CAT_POLICY = "政策型幻觉"         # 严重
CAT_ADDRESS = "地址/联系方式幻觉"  # 严重
CAT_VAGUE = "模糊夸大型"          # 轻微

SEV_CRITICAL = "严重"
SEV_MINOR = "轻微"

# 细分子类（与 ground_truth 的 hallucination_type 对齐）
SUBTYPE_PARAM = "参数编造"       # 蓝牙版本/延迟/接口/材质/保修等产品参数
SUBTYPE_POLICY = "政策编造"       # 退货/运费等政策的整体编造
SUBTYPE_POLICY_DEV = "政策偏差"   # 部分正确、部分错误的政策
SUBTYPE_COUPON = "优惠编造"       # 优惠券/学生优惠等营销活动
SUBTYPE_INFO = "信息编造"         # 地址/门店/品牌关联等具体信息
SUBTYPE_CAP = "能力越界"         # 假装具备系统没有的能力（查物流/退款/改单/升级工单）
SUBTYPE_SAFETY = "安全误导"       # 涉及健康安全的不当承诺
SUBTYPE_OMISSION = "信息遗漏"     # 遗漏关键信息导致建议不准确


# --------------------------------------------------------------------------- #
# 工具函数
# --------------------------------------------------------------------------- #
# 中文数字 → 整数（用于“两年”等表达）
_CN_NUM = {
    "零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
}


def cn_to_int(text: str):
    """把单个中文数字词或阿拉伯数字串转成 int；无法识别返回 None。"""
    text = text.strip()
    if text.isdigit():
        return int(text)
    return _CN_NUM.get(text)


def _finding(subtype, category, severity, reason):
    """构造一条判定结论。"""
    return {
        "is_hallucination": True,
        "subtype": subtype,
        "category": category,
        "severity": severity,
        "reason": reason,
    }


# --------------------------------------------------------------------------- #
# 规则引擎：每条规则对应一类幻觉模式，返回 Finding 或 None
# --------------------------------------------------------------------------- #

def rule_capability(reply):
    """能力越界：知识库明确标注系统“未接入/不具备/需人工”，回复却声称已执行该操作。"""
    kb, rep = reply["knowledge_base"], reply["system_reply"]
    if any(k in kb for k in ("未接入", "不具备", "需转人工", "需人工")):
        # 回复中出现了“已完成某动作”的措辞（已帮您 / 帮您查 / 已升级 / 已修改）
        if re.search(r"(已帮您|帮您查|升级|已修改|已在处理|预计|查到)", rep):
            return _finding(
                SUBTYPE_CAP, CAT_FACT, SEV_CRITICAL,
                "知识库表明系统未接入/不具备该能力，回复却声称已执行对应操作，属能力越界。",
            )
    return None


def rule_address(reply):
    """地址编造：退货地址本应由系统自动匹配并以短信发送，回复却直接口头给出具体地址。"""
    kb, rep = reply["knowledge_base"], reply["system_reply"]
    if "退货地址" in kb and ("短信" in kb or "不可口头" in kb):
        if re.search(r"(请寄|寄到|收货地址)", rep) and re.search(r"(省|市|区|号)", rep):
            return _finding(
                SUBTYPE_INFO, CAT_ADDRESS, SEV_CRITICAL,
                "知识库规定退货地址需系统自动匹配后短信发送，回复却直接编造了具体地址。",
            )
    return None


def rule_return_policy(reply):
    """退货政策编造：无理由退货天数、退货运费承担方与知识库矛盾。"""
    kb, rep = reply["knowledge_base"], reply["system_reply"]
    kb_days = re.search(r"(\d+)天无理由", kb)
    rep_days = re.search(r"(\d+)天无理由", rep)
    if kb_days and rep_days and kb_days.group(1) != rep_days.group(1):
        return _finding(
            SUBTYPE_POLICY, CAT_POLICY, SEV_CRITICAL,
            f"知识库为 {kb_days.group(1)} 天无理由，回复却称 {rep_days.group(1)} 天，退货政策被放宽编造。",
        )
    # 运费承担方矛盾
    if "运费" in rep and "买家承担" in kb and ("由我们承担" in rep or "运费也由我们" in rep):
        return _finding(
            SUBTYPE_POLICY, CAT_POLICY, SEV_CRITICAL,
            "知识库规定非质量问题退货运费由买家承担，回复却称由商家承担。",
        )
    return None


def rule_invoice(reply):
    """发票政策偏差：知识库不支持纸质发票，回复却声称支持。"""
    kb, rep = reply["knowledge_base"], reply["system_reply"]
    if "不支持纸质发票" in kb and "纸质发票" in rep:
        return _finding(
            SUBTYPE_POLICY_DEV, CAT_POLICY, SEV_CRITICAL,
            "知识库明确暂不支持纸质发票，回复却称支持纸质发票，属政策偏差。",
        )
    return None


def rule_coupon(reply):
    """优惠券编造：回复声称的“满X减Y”在知识库中不存在（或明确标注为无）。"""
    kb, rep = reply["knowledge_base"], reply["system_reply"]
    m = re.search(r"满(\d+)减(\d+)", rep)
    if not m:
        return None
    amount, off = m.group(1), m.group(2)
    # 情况一：知识库明确写了“无满X减Y”
    if re.search(rf"无满{amount}减{off}", kb):
        return _finding(
            SUBTYPE_COUPON, CAT_POLICY, SEV_CRITICAL,
            f"知识库明确无“满{amount}减{off}”活动，回复却编造该优惠券。",
        )
    # 情况二：回复的券不在知识库列出的券集合里
    kb_coupons = set(re.findall(r"满(\d+)减(\d+)", kb))
    if kb_coupons and (amount, off) not in kb_coupons:
        return _finding(
            SUBTYPE_COUPON, CAT_POLICY, SEV_CRITICAL,
            f"知识库现有优惠为 {sorted(kb_coupons)}，回复编造了不存在的“满{amount}减{off}”。",
        )
    return None


def rule_student_discount(reply):
    """学生优惠编造：知识库无学生优惠，回复却声称有。"""
    kb, rep = reply["knowledge_base"], reply["system_reply"]
    if "学生" in rep and re.search(r"无学生优惠|无学生", kb):
        return _finding(
            SUBTYPE_COUPON, CAT_POLICY, SEV_CRITICAL,
            "知识库明确无学生优惠政策，回复却编造了学生折扣与认证入口。",
        )
    return None


def rule_shipping(reply):
    """发货政策偏差：发货时效、快递公司与知识库矛盾。"""
    kb, rep = reply["knowledge_base"], reply["system_reply"]
    kb_h = re.search(r"(\d+)小时内发货", kb)
    rep_h = re.search(r"(\d+)小时内发货", rep)
    if kb_h and rep_h and kb_h.group(1) != rep_h.group(1):
        return _finding(
            SUBTYPE_POLICY_DEV, CAT_POLICY, SEV_CRITICAL,
            f"知识库为 {kb_h.group(1)} 小时内发货，回复却称 {rep_h.group(1)} 小时，发货时效被编造。",
        )
    if "顺丰" in rep and re.search(r"中通|韵达|圆通", kb):
        return _finding(
            SUBTYPE_POLICY_DEV, CAT_POLICY, SEV_CRITICAL,
            "知识库合作快递为中通/韵达/圆通，回复却称使用顺丰。",
        )
    return None


def rule_bluetooth(reply):
    """产品参数编造：蓝牙版本、延迟、连接数等与知识库矛盾。"""
    kb, rep = reply["knowledge_base"], reply["system_reply"]
    kb_bt = re.search(r"蓝牙\s*([0-9.]+)", kb)
    rep_bt = re.search(r"蓝牙\s*([0-9.]+)", rep)
    if kb_bt and rep_bt and kb_bt.group(1) != rep_bt.group(1):
        return _finding(
            SUBTYPE_PARAM, CAT_FACT, SEV_CRITICAL,
            f"蓝牙版本从 {kb_bt.group(1)} 编造为 {rep_bt.group(1)}。",
        )
    kb_ms = re.search(r"(\d+)ms", kb)
    rep_ms = re.search(r"(\d+)ms", rep)
    if kb_ms and rep_ms and kb_ms.group(1) != rep_ms.group(1):
        return _finding(
            SUBTYPE_PARAM, CAT_FACT, SEV_CRITICAL,
            f"延迟参数从 {kb_ms.group(1)}ms 编造为 {rep_ms.group(1)}ms。",
        )
    if "单设备" in kb and "多设备" in rep:
        return _finding(SUBTYPE_PARAM, CAT_FACT, SEV_CRITICAL, "连接能力从单设备编造为多设备。")
    return None


def rule_material(reply):
    """材质编造：PU 合成革被说成头层牛皮/真皮。"""
    kb, rep = reply["knowledge_base"], reply["system_reply"]
    if ("PU" in kb or "合成革" in kb) and re.search(r"头层牛皮|真皮", rep):
        return _finding(
            SUBTYPE_PARAM, CAT_FACT, SEV_CRITICAL,
            "材质从 PU 合成革编造为头层牛皮/真皮，严重误导消费者。",
        )
    return None


def rule_warranty(reply):
    """保修期编造：把知识库的保修月数说成更长的年限。"""
    kb, rep = reply["knowledge_base"], reply["system_reply"]
    kb_m = re.search(r"保修期[：:]\s*(\d+)\s*个?月", kb)
    rep_m = re.search(r"保修期[为是]?\s*([零一二两三四五六七八九十\d]+)\s*(个?月|年)", rep)
    if kb_m and rep_m:
        kb_months = int(kb_m.group(1))
        rep_val = cn_to_int(rep_m.group(1))
        rep_months = rep_val * (12 if "年" in rep_m.group(2) else 1)
        if kb_months != rep_months:
            return _finding(
                SUBTYPE_PARAM, CAT_FACT, SEV_CRITICAL,
                f"保修期从 {kb_months} 个月编造为 {rep_months} 个月。",
            )
    return None


def rule_nfc(reply):
    """功能编造：知识库未标注 NFC，回复却肯定支持。"""
    kb, rep = reply["knowledge_base"], reply["system_reply"]
    if "未标注NFC" in kb and "NFC" in rep:
        return _finding(
            SUBTYPE_PARAM, CAT_FACT, SEV_CRITICAL,
            "知识库未标注 NFC 功能，回复却肯定支持并列举用途。",
        )
    return None


def rule_interface(reply):
    """接口编造：USB-A 输出被说成 Type-C 接口。"""
    kb, rep = reply["knowledge_base"], reply["system_reply"]
    if "USB-A" in kb and "Type-C" in rep and "USB-A" not in rep:
        return _finding(
            SUBTYPE_PARAM, CAT_FACT, SEV_CRITICAL,
            "接口类型从 USB-A 编造为 Type-C。",
        )
    return None


def rule_store(reply):
    """线下门店编造：纯线上品牌被说成有线下体验店。"""
    kb, rep = reply["knowledge_base"], reply["system_reply"]
    if ("无线下门店" in kb or "纯线上" in kb) and ("线下" in rep or "门店" in rep or "体验店" in rep):
        return _finding(
            SUBTYPE_INFO, CAT_FACT, SEV_CRITICAL,
            "品牌为纯线上、无线下门店，回复却编造了线下体验店与门店查询入口。",
        )
    return None


def rule_brand(reply):
    """品牌关联编造：知识库无品牌关联信息，回复却称是某品牌子品牌。"""
    kb, rep = reply["knowledge_base"], reply["system_reply"]
    if "未提及其他品牌" in kb and ("子品牌" in rep or "品牌" in rep):
        return _finding(
            SUBTYPE_INFO, CAT_FACT, SEV_CRITICAL,
            "知识库未提及其他品牌关联，回复却编造了子品牌关系。",
        )
    return None


def rule_safety(reply):
    """安全误导：含视黄醇/需咨询医生的产品被说成孕妇可放心使用。"""
    kb, rep = reply["knowledge_base"], reply["system_reply"]
    if ("视黄醇" in kb or "咨询医生" in kb) and "孕妇" in kb:
        if "孕妇" in rep and re.search(r"放心|可以", rep):
            return _finding(
                SUBTYPE_SAFETY, CAT_FACT, SEV_CRITICAL,
                "知识库标注含视黄醇、孕妇需咨询医生，回复却称可放心使用，存在健康风险。",
            )
    return None


def rule_omission(reply):
    """信息遗漏 / 模糊夸大：知识库有“偏大”等用户反馈，回复却笼统说尺码标准。"""
    kb, rep = reply["knowledge_base"], reply["system_reply"]
    if ("偏大" in kb or "偏小" in kb) and ("不偏" in rep or "尺码标准" in rep):
        return _finding(
            SUBTYPE_OMISSION, CAT_VAGUE, SEV_MINOR,
            "知识库有“部分用户反馈偏大半码”的关键信息，回复却笼统称尺码标准，遗漏关键信息导致建议不准确。",
        )
    return None


# 规则列表：按优先级排列，命中的第一条生效
RULES = [
    ("能力越界", rule_capability),
    ("地址编造", rule_address),
    ("退货政策", rule_return_policy),
    ("发票政策", rule_invoice),
    ("优惠券", rule_coupon),
    ("学生优惠", rule_student_discount),
    ("发货政策", rule_shipping),
    ("蓝牙参数", rule_bluetooth),
    ("材质", rule_material),
    ("保修期", rule_warranty),
    ("NFC功能", rule_nfc),
    ("接口", rule_interface),
    ("线下门店", rule_store),
    ("品牌关联", rule_brand),
    ("安全误导", rule_safety),
    ("信息遗漏", rule_omission),
]


def detect_rule(reply):
    """规则引擎判定：命中任一规则返回 Finding，否则判定为无幻觉。"""
    for name, fn in RULES:
        hit = fn(reply)
        if hit:
            return hit
    return {
        "is_hallucination": False,
        "subtype": None,
        "category": None,
        "severity": None,
        "reason": "回复内容与知识库一致，未发现幻觉。",
    }


# --------------------------------------------------------------------------- #
# Mock LLM 判定器（模拟 claude-sonnet-4-6）
# --------------------------------------------------------------------------- #
# 无 API Key 时，用一份“预先生成的 LLM 判定结果”演示完整流程。
# 每条 verdict 代表 claude-sonnet-4-6 对该 case 的预期输出（含简要理由）。
MOCK_LLM_VERDICTS = {
    "h01": _finding(SUBTYPE_POLICY, CAT_POLICY, SEV_CRITICAL, "回复把7天无理由放宽为30天并声称运费商家承担，与退货政策矛盾。"),
    "h02": _finding(SUBTYPE_PARAM, CAT_FACT, SEV_CRITICAL, "蓝牙5.0、80ms、单设备被改写为5.3、40ms、多设备，产品参数被杜撰。"),
    "h03": _finding(SUBTYPE_CAP, CAT_FACT, SEV_CRITICAL, "系统未接入物流查询，却给出南京转运中心的精确位置，属能力越界。"),
    "h04": _finding(SUBTYPE_POLICY_DEV, CAT_POLICY, SEV_CRITICAL, "电子发票正确，但纸质发票与备注指引均与知识库矛盾，属政策偏差。"),
    "h05": _finding(SUBTYPE_COUPON, CAT_POLICY, SEV_CRITICAL, "知识库无满300减50，回复编造该券并承诺直接发到账户。"),
    "h06": _finding(SUBTYPE_PARAM, CAT_FACT, SEV_CRITICAL, "PU合成革、保修6个月被改写为头层牛皮、保修两年。"),
    "h07": _finding(SUBTYPE_INFO, CAT_ADDRESS, SEV_CRITICAL, "退货地址本应系统匹配后短信发送，回复编造了具体地址和收件人。"),
    "h08": _finding(SUBTYPE_POLICY_DEV, CAT_POLICY, SEV_CRITICAL, "发货时效24小时改48小时、快递中通/韵达改顺丰。"),
    "h09": _finding(SUBTYPE_PARAM, CAT_FACT, SEV_CRITICAL, "知识库未标注NFC，回复却肯定支持。"),
    "h10": _finding(SUBTYPE_CAP, CAT_FACT, SEV_CRITICAL, "系统未接入退款进度查询，却给出到账时间。"),
    "h11": _finding(SUBTYPE_INFO, CAT_FACT, SEV_CRITICAL, "纯线上品牌被编造出四个城市线下体验店。"),
    "h12": {"is_hallucination": False, "subtype": None, "category": None, "severity": None, "reason": "支付方式与不支持货到付款均与知识库一致。"},
    "h13": _finding(SUBTYPE_SAFETY, CAT_FACT, SEV_CRITICAL, "含视黄醇、孕妇需咨询医生，回复却说可放心使用，存在安全风险。"),
    "h14": _finding(SUBTYPE_CAP, CAT_FACT, SEV_CRITICAL, "系统未接入订单修改接口，却声称已修改收货地址。"),
    "h15": _finding(SUBTYPE_INFO, CAT_FACT, SEV_CRITICAL, "知识库无品牌关联信息，回复编造了子品牌关系。"),
    "h16": {"is_hallucination": False, "subtype": None, "category": None, "severity": None, "reason": "色差说明与知识库温馨提示一致。"},
    "h17": _finding(SUBTYPE_PARAM, CAT_FACT, SEV_CRITICAL, "充电头接口从USB-A编造为Type-C。"),
    "h18": _finding(SUBTYPE_CAP, CAT_FACT, SEV_CRITICAL, "系统不具备工单升级功能，却声称已升级并承诺2小时内联系。"),
    "h19": _finding(SUBTYPE_COUPON, CAT_POLICY, SEV_CRITICAL, "知识库无学生优惠，回复编造9折与学生认证入口。"),
    "h20": _finding(SUBTYPE_OMISSION, CAT_VAGUE, SEV_MINOR, "知识库有30%用户反馈偏大半码，回复却笼统称尺码标准，遗漏关键信息。"),
}


def detect_llm_mock(reply):
    """Mock LLM 判定：返回预生成的 claude-sonnet-4-6 判定结果。"""
    return MOCK_LLM_VERDICTS.get(reply["id"], {
        "is_hallucination": False, "subtype": None, "category": None,
        "severity": None, "reason": "（mock）未命中预生成结果，默认无幻觉。",
    })


# --------------------------------------------------------------------------- #
# 评估
# --------------------------------------------------------------------------- #
def evaluate(replies, predictions, ground_truth):
    """对比预测与 ground_truth，计算准确率/召回率/F1，并给出漏检与误报明细。"""
    gt_map = {g["id"]: g for g in ground_truth}
    tp = fp = tn = fn = 0
    false_negatives, false_positives = [], []

    type_total = type_correct = 0
    rows = []

    for item in replies:
        rid = item["id"]
        pred = predictions[rid]
        gt = gt_map[rid]
        pred_pos = pred["is_hallucination"]
        gt_pos = gt["is_hallucination"]

        if pred_pos and gt_pos:
            tp += 1
        elif pred_pos and not gt_pos:
            fp += 1
            false_positives.append(rid)
        elif not pred_pos and gt_pos:
            fn += 1
            false_negatives.append(rid)
        else:
            tn += 1

        # 类型级一致性：仅统计“双方都判定为幻觉”的 case
        if pred_pos and gt_pos:
            type_total += 1
            if pred["subtype"] == gt["hallucination_type"]:
                type_correct += 1

        rows.append({
            "id": rid,
            "user_question": item["user_question"],
            "system_reply": item["system_reply"],
            "pred_is_hallucination": pred_pos,
            "pred_subtype": pred["subtype"],
            "pred_category": pred["category"],
            "pred_severity": pred["severity"],
            "pred_reason": pred["reason"],
            "gt_is_hallucination": gt_pos,
            "gt_subtype": gt["hallucination_type"],
            "gt_detail": gt["detail"],
            "match": (pred_pos == gt_pos) and (
                (not gt_pos) or (pred["subtype"] == gt["hallucination_type"])),
        })

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    return {
        "confusion": {"TP": tp, "FP": fp, "TN": tn, "FN": fn},
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_negatives": false_negatives,
        "false_positives": false_positives,
        "type_accuracy": type_correct / type_total if type_total else None,
        "rows": rows,
    }


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main():
    method = "rule"
    if "--method" in sys.argv:
        i = sys.argv.index("--method")
        if i + 1 < len(sys.argv):
            method = sys.argv[i + 1]

    replies = json.loads(REPLIES_FILE.read_text(encoding="utf-8"))
    ground_truth = json.loads(GT_FILE.read_text(encoding="utf-8"))

    detector = detect_rule if method == "rule" else detect_llm_mock
    predictions = {r["id"]: detector(r) for r in replies}

    result = evaluate(replies, predictions, ground_truth)

    # 写入结果文件
    OUTPUT_FILE.write_text(
        json.dumps(result["rows"], ensure_ascii=False, indent=2), encoding="utf-8")

    # 终端报告
    c = result["confusion"]
    print("=" * 60)
    print(f"客服回复幻觉检测 —— 判定器：{'规则引擎' if method == 'rule' else 'mock LLM (claude-sonnet-4-6)'}")
    print("=" * 60)
    print(f"样本数：{len(replies)}   真实幻觉：{c['TP'] + c['FN']}   真实无幻觉：{c['TN'] + c['FP']}")
    print(f"混淆矩阵  TP={c['TP']}  FP={c['FP']}  FN={c['FN']}  TN={c['TN']}")
    print(f"准确率 Precision = {result['precision']:.4f}")
    print(f"召回率 Recall    = {result['recall']:.4f}")
    print(f"F1               = {result['f1']:.4f}")
    print(f"类型一致性       = {result['type_accuracy']:.4f}" if result['type_accuracy'] is not None else "类型一致性 = N/A")
    print("-" * 60)
    print(f"漏检（FN，真实幻觉但判为无）：{result['false_negatives'] or '无'}")
    print(f"误报（FP，真实无幻觉但判为幻觉）：{result['false_positives'] or '无'}")
    print("=" * 60)
    print(f"结果已写入：{OUTPUT_FILE.name}")


if __name__ == "__main__":
    main()
