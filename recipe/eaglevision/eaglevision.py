import logging
import re

import torch

from verl.utils.dataset.rl_dataset import RLHFDataset

logger = logging.getLogger(__name__)


class VSIBenchRLHFDataset(RLHFDataset):

    def __getitem__(self, item):
        row_dict: dict = self.dataframe[item]
        extra_info = row_dict.get("extra_info", {}) or {}

        original_user_content = row_dict[self.prompt_key][1]["content"]

        if isinstance(original_user_content, str):
            user_content = (
                f"{original_user_content}\n\n"
                "Think first. If needed, call video_image_sample_tool to obtain a real and clear video frame, "
                "then answer.\n"
                "The output format must strictly be: "
                "<think>...</think> <tool_call>...</tool_call> (if tools are needed) "
                "or <think>...</think> <answer>...</answer>"
            )
        elif isinstance(original_user_content, list):
            user_content = list(original_user_content)
            user_content.append({
                "type": "text",
                "text": (
                    "\n\nThink first. If needed, call video_image_sample_tool to obtain a real and clear "
                    "video frame, then answer.\n"
                    "The output format must strictly be: "
                    "<think>...</think> <tool_call>...</tool_call> (if tools are needed) "
                    "or <think>...</think> <answer>...</answer>"
                ),
            })
        else:
            user_content = original_user_content

        row_dict[self.prompt_key] = [
            {
                "role": "system",
                "content": "You are a helpful assistant.",
            },
            {
                "role": "user",
                "content": user_content,
            },
        ]

        row_dict["raw_prompt"] = self._build_messages(row_dict)
        row_dict["dummy_tensor"] = torch.tensor([0], dtype=torch.uint8)

        index = extra_info.get("index", 0)
        tools_kwargs = {
            "video_image_sample_tool": {
                "create_kwargs": {
                    "extra_info": {
                        "base_data_path": extra_info.get("base_data_path", ""),
                        "scene_name": extra_info.get("scene_name", ""),
                        "meta_json_path": extra_info.get("meta_json_path", ""),
                        "image_dir_path": extra_info.get("image_dir_path", ""),
                    },
                },
            },
        }

        row_dict["index"] = index
        row_dict["tools_kwargs"] = tools_kwargs
        row_dict["agent_name"] = "tool_agent"

        return row_dict


LAMBDA_TOOL = 0.4
LAMBDA_SPATIAL = 1.0


def compute_score(
    data_source: str, solution_str: str, ground_truth: str, extra_info=None
) -> float:
    extra_info = extra_info or {}
    is_format_error = False

    if solution_str.count("<think>") != solution_str.count("</think>"):
        is_format_error = True

    predict_no_think = (
        solution_str.split("</think>")[-1].strip()
        if "</think>" in solution_str
        else solution_str.strip()
    )
    if predict_no_think.count("<answer>") != predict_no_think.count("</answer>"):
        is_format_error = True

    answer_text = ""
    answer_match = re.search(r"<answer>(.*?)</answer>", solution_str, re.DOTALL)
    if answer_match:
        answer_text = answer_match.group(1).strip()
    else:
        is_format_error = True
        tr_match = re.search(
            r"</tool_response>\s*assistant\s*\n(.*?)$",
            predict_no_think,
            re.DOTALL | re.MULTILINE,
        )
        if tr_match:
            answer_text = tr_match.group(1).strip()
        elif "</think>" in solution_str:
            remaining = predict_no_think
            remaining = re.sub(r"<tool_call>.*?</tool_call>", "", remaining, flags=re.DOTALL)
            remaining = re.sub(r"<tool_response>.*?</tool_response>", "", remaining, flags=re.DOTALL)
            remaining = re.sub(r"\b(user|assistant)\b", "", remaining)
            answer_text = remaining.strip()
        else:
            answer_text = solution_str.strip()

    if not answer_text:
        answer_text = solution_str.strip()

    try:
        is_number = bool(
            re.fullmatch(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", ground_truth.strip())
        )
    except Exception:
        is_number = False

    if is_number:
        gt_val = float(ground_truth)
        try:
            pred_val = float(answer_text)
            r_acc = 1.0 - min(1.0, abs(pred_val - gt_val) / (abs(gt_val) + 1e-4))
        except ValueError:
            r_acc = 0.0
            is_format_error = True
    else:
        r_acc = 1.0 if ground_truth.strip() == answer_text.strip() else 0.0
        if r_acc == 0.0 and len(ground_truth) != len(answer_text):
            is_format_error = True

    if len(answer_text) >= 1000:
        r_acc = 0.0
        is_format_error = True

    r_format = -1.0 if is_format_error else 0.0

    tool_call_count = len(re.findall(r"<tool_call>.*?</tool_call>", solution_str, re.DOTALL))
    r_tool = 1.0 if (r_acc >= 0.5 and tool_call_count > 0) else 0.0

    # Match the paper's trajectory-level spatial penalty:
    # apply a single negative reward if any query falls below the retrieval threshold.
    tool_rewards = extra_info.get("tool_rewards", [])
    r_spatial = min(tool_rewards) if any(reward < 0 for reward in tool_rewards) else 0.0

    final_score = (
        0.8 * r_acc
        + 0.2 * r_format
        + LAMBDA_TOOL * r_tool
        + LAMBDA_SPATIAL * r_spatial
    )

    logger.debug(
        f"[EagleVision] gt={ground_truth}, ans={answer_text[:80]}, "
        f"R_acc={r_acc:.2f}, R_fmt={r_format:.1f}, R_tool={r_tool:.1f}(n={tool_call_count}), "
        f"R_spatial={r_spatial:.2f}, final={final_score:.2f}"
    )

    return final_score


if __name__ == "__main__":
    print("=== R_acc tests ===")
    sol1 = "<think>count</think><answer>5</answer>"
    print(f"exact numeric:  {compute_score('v', sol1, '5')}")

    sol2 = "<think>approx</think><answer>4.9</answer>"
    print(f"close numeric:  {compute_score('v', sol2, '5')}")

    print("\n=== R_tool tests ===")
    sol3 = (
        "<think>look</think>"
        '<tool_call>{"name":"video_image_sample_tool","arguments":{"camera":[1,2,90]}}</tool_call>'
        "<tool_response>frame</tool_response>"
        "<answer>left</answer>"
    )
    print(f"correct+tool:   {compute_score('v', sol3, 'left')}")

    sol4 = (
        "<think>look</think>"
        '<tool_call>{"name":"video_image_sample_tool","arguments":{"camera":[1,2,90]}}</tool_call>'
        "<tool_response>frame</tool_response>"
        "<answer>right</answer>"
    )
    print(f"wrong+tool:     {compute_score('v', sol4, 'left')}")

    print("\n=== R_spatial tests ===")
    ei_ok = {"tool_rewards": [0.0, 0.0]}
    ei_bad = {"tool_rewards": [0.0, -0.1]}
    sol5 = (
        "<think>look</think>"
        '<tool_call>{"name":"video_image_sample_tool","arguments":{"camera":[1,2,90]}}</tool_call>'
        "<tool_response>frame</tool_response>"
        '<tool_call>{"name":"video_image_sample_tool","arguments":{"camera":[3,4,180]}}</tool_call>'
        "<tool_response>frame2</tool_response>"
        "<answer>left</answer>"
    )
    print(f"spatial OK:     {compute_score('v', sol5, 'left', ei_ok)}")
    print(f"spatial BAD:    {compute_score('v', sol5, 'left', ei_bad)}")

    print("\n=== R_format tests ===")
    sol6 = "<think>answer is left</think>"
    print(f"no answer tag:  {compute_score('v', sol6, 'left')}")
