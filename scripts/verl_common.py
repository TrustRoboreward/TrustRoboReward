#!/usr/bin/env python3
from __future__ import annotations

import re
from typing import Dict, List, Optional


SYSTEM_PROMPT = (
    "You are a strict, impartial, and consistent video judge for robot task evaluation.\n"
    "You must evaluate robot performance based solely on what is visible in the video.\n"
    "Be concrete and factual. Do not invent objects or events that are not visible.\n"
    "Follow the provided rubric exactly and output ONLY in the required XML format."
)

SCOREA_USER_TEMPLATE = (
    "<video>\n"
    "Task Instruction:\n"
    "{action_text}\n\n"
    "Scoring Rubric (judge only the final state, ignore time limits):\n"
    "1 - No Success: The final state shows no goal-relevant change for the task "
    "(e.g., the robot handled a completely different object or made no meaningful motion).\n"
    "2 - Minimal Progress: The final state shows a small but insufficient change "
    "toward the goal (e.g., the robot moved toward the target but did not meaningfully interact with it).\n"
    "3 - Partial Completion: The final state shows good progress toward the goal "
    "but violates more than one requirement or a major requirement "
    "(e.g., the primary spatial relation is incorrect, or the wrong object identity was used).\n"
    "4 - Near Completion: The final state is correct in region and intent "
    "but misses a single minor requirement "
    "(e.g., the target object is correctly placed relative to the reference, "
    "but an auxiliary constraint like gripper release, orientation tolerance, "
    "or a secondary support surface is missed).\n"
    "5 - Perfect Completion: The final state fully satisfies all the requirements of the task.\n\n"
    "Clarification for scoring 3 vs 4 (MINOR vs MAJOR requirements):\n"
    "- Treat a requirement as MINOR when the primary object identity and primary spatial relation "
    "to the reference object are satisfied, but an auxiliary constraint is missed.\n"
    "- Examples of auxiliary (MINOR) constraints: remaining on the same support surface, "
    "holding/releasing the gripper at the end, small orientation or placement tolerances, "
    "or cosmetic positioning details that do not change the core relation.\n"
    "- Use score 4 (Near Completion) if all core elements are correct but one auxiliary constraint is missed.\n"
    "- Use score 3 (Partial Completion) only when multiple constraints are missed "
    "or when the missed constraint is central to the task identity.\n\n"
    "Important:\n"
    "- Judge ONLY the final state shown in the video, not intermediate steps.\n"
    "- Be concrete and factual. Do not invent objects or events not visible in the video.\n"
    "- Pay special attention to the last frame for the final state assessment.\n\n"
    "Return an integer score from 1 to 5 and a brief reason (1-2 sentences).\n"
    "Output format:\n"
    "<reason>...</reason>\n"
    "<answer>Score: [X]</answer>"
)

SCOREB_USER_TEMPLATE = (
    "<video>\n"
    "Question:\n"
    "{question}\n\n"
    "Candidate Answer:\n"
    "{answer_text}\n\n"
    "Answer Quality Rubric:\n"
    "1 - Completely incorrect: The answer is entirely wrong, hallucinated, "
    "or not grounded in the video content. It contradicts what is visible "
    "or fabricates objects/events that do not appear.\n"
    "2 - Slightly relevant: The answer shows some awareness of the video topic "
    "but is mostly wrong, missing key details, or includes significant hallucinations.\n"
    "3 - Partially correct: The answer captures some correct elements "
    "but has notable errors, misidentifies important objects or actions, "
    "or omits important points that are clearly visible in the video.\n"
    "4 - Mostly correct: The answer is largely accurate and grounded in the video, "
    "with only minor omissions, imprecise descriptions, or trivial inaccuracies.\n"
    "5 - Completely correct: The answer is fully accurate, well-grounded in the video, "
    "concise, and covers all key objects and actions relevant to the question.\n\n"
    "Important:\n"
    "- Evaluate the answer strictly based on what is visible in the video.\n"
    "- Penalize hallucinated content: objects, actions, or details not present in the video.\n"
    "- Consider factual accuracy, visual grounding, and coverage of key details.\n\n"
    "Return an integer score from 1 to 5 and a brief reason (1-2 sentences).\n"
    "Output format:\n"
    "<reason>...</reason>\n"
    "<answer>Score: [X]</answer>"
)

PAIRA_USER_TEMPLATE = (
    "=== Video A (frames below) ===\n"
    "<video>\n"
    "=== Video B (frames below) ===\n"
    "<video>\n"
    "The FIRST video corresponds to Candidate A.\n"
    "The SECOND video corresponds to Candidate B.\n\n"
    "Task Instruction:\n"
    "{action_text}\n\n"
    "You are comparing two robot execution videos for the same task.\n"
    "Choose the video that shows better task completion. Your evaluation should consider:\n"
    "- Whether the correct object was manipulated\n"
    "- Whether the target spatial relation was achieved\n"
    "- Whether all task requirements were satisfied\n"
    "- The overall degree of progress toward the goal\n\n"
    "The final outcome (what state the task is in at the end) is the primary criterion. "
    "The execution process (efficiency, smoothness, side effects) "
    "serves as a secondary tiebreaker when both candidates reach similar final states.\n\n"
    "IMPORTANT: To avoid order bias, analyze Candidate B FIRST, then Candidate A.\n\n"
    "Step 1: Watch Candidate B fully. Describe what the robot did and what the final state looks like.\n"
    "Step 2: Watch Candidate A fully. Describe what the robot did and what the final state looks like.\n"
    "Step 3: Compare the two. Which video shows more progress toward completing the task? "
    "If one clearly achieved more, choose it. "
    "Only declare [C] (tie) when both videos genuinely show the same level of task completion "
    "and you cannot identify any meaningful difference.\n\n"
    "Be concrete and factual - do not invent objects or events not visible in the videos. "
    "Avoid any position biases and ensure that the order in which the videos "
    "were presented does not influence your judgment.\n\n"
    "Output format:\n"
    "<analysis_B>Candidate B: what the robot did and the final state</analysis_B>\n"
    "<analysis_A>Candidate A: what the robot did and the final state</analysis_A>\n"
    "<reason>Brief comparison - which achieved more toward the task goal</reason>\n"
    "<answer>[A]</answer> or <answer>[B]</answer> or <answer>[C]</answer>"
)

PAIRB_USER_TEMPLATE = (
    "<video>\n"
    "Question:\n"
    "{question}\n\n"
    "Candidate A Answer:\n"
    "{answer_a}\n\n"
    "Candidate B Answer:\n"
    "{answer_b}\n\n"
    "You are comparing two candidate answers to the above question about the video.\n"
    "Choose the answer that better addresses the question. Your evaluation should consider:\n"
    "- Factual accuracy: does the answer correctly describe what happened in the video?\n"
    "- Absence of hallucination: does the answer avoid fabricating objects, actions, or details not visible?\n"
    "- Visual grounding: is the answer based on what is actually shown in the video?\n"
    "- Coverage: does the answer address the key objects and actions relevant to the question?\n\n"
    "Factual accuracy and absence of hallucination are the primary criteria. "
    "Coverage and level of detail serve as secondary tiebreakers "
    "when both candidates are equally accurate.\n\n"
    "Do not let the length of the answers influence your evaluation. "
    "Evaluate strictly based on what is visible in the video.\n\n"
    "IMPORTANT: To avoid order bias, analyze Candidate B FIRST, then Candidate A.\n\n"
    "Step 1: Read Candidate B. Assess its factual accuracy and whether it hallucinates.\n"
    "Step 2: Read Candidate A. Assess its factual accuracy and whether it hallucinates.\n"
    "Step 3: Compare the two. Which answer is more accurate and better grounded in the video? "
    "If one is clearly more accurate, choose it. "
    "Only declare [C] (tie) when both answers are genuinely equal in quality "
    "and you cannot identify any meaningful difference.\n\n"
    "Be concrete and factual - do not invent details not visible in the video. "
    "Avoid any position biases and ensure that the order in which the answers "
    "were presented does not influence your judgment.\n\n"
    "Output format:\n"
    "<analysis_B>Candidate B: accuracy assessment and key observations</analysis_B>\n"
    "<analysis_A>Candidate A: accuracy assessment and key observations</analysis_A>\n"
    "<reason>Brief comparison - which answer is more accurate and complete</reason>\n"
    "<answer>[A]</answer> or <answer>[B]</answer> or <answer>[C]</answer>"
)

_ANSWER_BLOCK_RE = re.compile(r"<answer>(.*?)</answer>", re.IGNORECASE | re.DOTALL)
_SCORE_BRACKET_RE = re.compile(r"\bSCORE\s*:\s*\[\s*([1-5])\s*\]", re.IGNORECASE)
_FIRST_VALID_INT_RE = re.compile(r"(?<!\d)([1-5])(?!\d)")
_PAIR_BRACKET_RE = re.compile(r"\[\s*([ABC])\s*\]", re.IGNORECASE)
_WINNER_RE = re.compile(r"\bWINNER\s*:\s*(A|B|C|TIE)\b", re.IGNORECASE)


def round_half_up(value: float) -> int:
    # Avoid banker's rounding for xx.5.
    return int(value + 0.5)


def count_video_placeholders(text: str) -> int:
    return text.count("<video>")


def extract_answer_block(model_output: str) -> Optional[str]:
    if not isinstance(model_output, str):
        return None
    m = _ANSWER_BLOCK_RE.search(model_output)
    if not m:
        return None
    return m.group(1).strip()


def _pair_label_from_text(text: str) -> Optional[str]:
    if not isinstance(text, str):
        return None
    text = text.strip()
    if not text:
        return None

    m = _PAIR_BRACKET_RE.search(text)
    if m:
        return m.group(1).upper()

    m = _WINNER_RE.search(text)
    if m:
        val = m.group(1).upper()
        return "C" if val == "TIE" else val

    if text in {"A", "B", "C"}:
        return text
    if text.upper() == "TIE":
        return "C"
    return None


def parse_score_from_output(model_output: str) -> Optional[int]:
    answer = extract_answer_block(model_output)
    if answer is None:
        return None

    m = _SCORE_BRACKET_RE.search(answer)
    if m:
        return int(m.group(1))

    m = _FIRST_VALID_INT_RE.search(answer)
    if m:
        return int(m.group(1))
    return None


def parse_pair_label_from_output(model_output: str) -> Optional[str]:
    answer = extract_answer_block(model_output)
    if answer is None:
        return None
    return _pair_label_from_text(answer)


def parse_winner_from_output(model_output: str) -> Optional[str]:
    # Backward-compatible alias.
    return parse_pair_label_from_output(model_output)


def swap_pair_label(label: str) -> Optional[str]:
    x = str(label or "").strip().upper()
    if x == "A":
        return "B"
    if x == "B":
        return "A"
    if x == "C":
        return "C"
    return None


def compute_rule_reward(data_source: str, model_output: str, ground_truth: str) -> Dict:
    out = {
        "reward": 0.0,
        "invalid": False,
        "parsed_answer": extract_answer_block(model_output),
        "pred_score": None,
        "pred_winner": None,
    }
    src = (data_source or "").strip()

    if src in {"scoreA", "scoreB"}:
        pred = parse_score_from_output(model_output)
        out["pred_score"] = pred
        try:
            gold = int(str(ground_truth).strip())
        except ValueError:
            out["invalid"] = True
            return out
        if pred is None:
            out["invalid"] = True
            return out
        out["reward"] = max(0.0, 1.0 - (abs(pred - gold) / 4.0))
        return out

    if src in {"pairA", "pairB"}:
        pred = parse_pair_label_from_output(model_output)
        out["pred_winner"] = pred
        gold = str(ground_truth).strip().upper()
        if pred is None or gold not in {"A", "B", "C"}:
            out["invalid"] = True
            return out
        out["reward"] = 1.0 if pred == gold else 0.0
        return out

    out["invalid"] = True
    return out


def interleave_text_with_videos(text: str, videos: List[Dict]) -> List[Dict]:
    expected = count_video_placeholders(text)
    if expected != len(videos):
        raise ValueError(
            f"placeholder/video count mismatch: placeholders={expected}, videos={len(videos)}"
        )
    if expected == 0:
        return [{"type": "text", "text": text}]

    chunks = text.split("<video>")
    content: List[Dict] = []

    if chunks[0]:
        content.append({"type": "text", "text": chunks[0]})

    for idx, video_item in enumerate(videos):
        media = {
            "type": "video",
            "video": video_item["video"],
        }
        if "fps" in video_item:
            media["fps"] = video_item["fps"]
        content.append(media)
        tail = chunks[idx + 1]
        if tail:
            content.append({"type": "text", "text": tail})
    return content
