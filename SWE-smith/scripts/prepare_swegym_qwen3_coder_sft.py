import argparse
import ast
import hashlib
import json
import re
import statistics
import sys
from pathlib import Path

import pyarrow.parquet as parquet
from transformers import AutoConfig
from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parents[2]
WATERMARK_SRC = ROOT / "watermark-pipeline/src"
if str(WATERMARK_SRC) not in sys.path:
    sys.path.insert(0, str(WATERMARK_SRC))

from watermark_pipeline.core.runtime_config import (  # noqa: E402
    env_relpath,
    env_text,
    load_repo_env,
)


load_repo_env()
MODEL = env_relpath("SWEGYM_MODEL_DIR")
SOURCE = env_relpath("SWEGYM_WATERMARKED_TRAINING_SOURCE")
OUTPUT = env_relpath("SWEGYM_SFT_DATASET_DIR")
REPLACEMENTS = env_relpath("SWEGYM_TRAINING_REPLACEMENTS")
DATASET_NAME = env_text("SWEGYM_SFT_DATASET_NAME")
CONTINUE_PROMPT = "Please continue working on the task on whatever approach you think is suitable."
FUNCTION_PATTERN = re.compile(r"<function=([A-Za-z0-9_]+)>(.*?)</function>", re.DOTALL)
PARAMETER_PATTERN = re.compile(r"<parameter=([^>]+)>(.*?)</parameter>", re.DOTALL)
OBSERVATION_PATTERN = re.compile(r"^EXECUTION RESULT of \[([^\]]+)\]:\s*", re.DOTALL)
PROBLEM_PATTERN = re.compile(r"<pr_description>\s*(.*?)\s*</pr_description>", re.DOTALL)
WORKSPACE_PATTERN = re.compile(r"<uploaded_files>\s*(.*?)\s*</uploaded_files>", re.DOTALL)

SYSTEM = "You are a helpful assistant that can interact with a computer to solve tasks."

INSTANCE_TEMPLATE = """<uploaded_files>
/testbed
</uploaded_files>
I've uploaded a python code repository in the directory /testbed. Consider the following PR description:

<pr_description>
{problem_statement}
</pr_description>

Can you help me implement the necessary changes to the repository so that the requirements specified in the <pr_description> are met?
I've already taken care of all changes to any of the test files described in the <pr_description>. This means you DON'T have to modify the testing logic or any of the tests in any way!
Your task is to make the minimal changes to non-tests files in the /testbed directory to ensure the <pr_description> is satisfied.
Follow these steps to resolve the issue:
1. As a first step, it might be a good idea to find and read code relevant to the <pr_description>
2. Create a script to reproduce the error and execute it with `python <filename.py>` using the bash tool, to confirm the error
3. Edit the sourcecode of the repo to resolve the issue
4. Rerun your reproduce script and confirm that the error is fixed!
5. Think about edgecases and make sure your fix handles them as well
Your thinking should be thorough and so it's fine if it's very long."""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Runs a bash command in the repository environment.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The bash command to execute.",
                    }
                },
                "required": ["command"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "str_replace_editor",
            "description": "Custom editing tool for viewing, creating and editing files. It supports view, create, str_replace, insert and undo_edit commands. File paths are absolute paths inside the repository environment.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The editing command.",
                        "enum": ["view", "create", "str_replace", "insert", "undo_edit"],
                    },
                    "path": {
                        "type": "string",
                        "description": "Absolute path to a file or directory, such as /testbed/file.py or /testbed.",
                    },
                    "file_text": {"type": "string", "description": "Content to write when creating a file."},
                    "old_str": {"type": "string", "description": "Exact text to replace."},
                    "new_str": {"type": "string", "description": "Replacement or insertion text."},
                    "insert_line": {"type": "integer", "description": "Line after which new_str is inserted."},
                    "view_range": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "description": "Optional inclusive line range to display.",
                    },
                },
                "required": ["command", "path"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit",
            "description": "Submit the current repository changes and finish the task.",
            "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
        },
    },
]

def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def clean_argument(value):
    value = value.strip("\r\n")
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return value


def parse_action(content):
    matches = list(FUNCTION_PATTERN.finditer(content))
    if not matches:
        return None
    if len(matches) != 1:
        raise ValueError(f"Expected one source tool call in assistant message, found {len(matches)}")
    match = matches[0]
    source_name = match.group(1)
    body = match.group(2)
    arguments = {}
    for parameter in PARAMETER_PATTERN.finditer(body):
        key = parameter.group(1).strip()
        value = parameter.group(2)
        if key == "view_range":
            parsed = clean_argument(value)
            if parsed is None:
                continue
            if isinstance(parsed, tuple):
                parsed = list(parsed)
            if not isinstance(parsed, list):
                raise ValueError(f"Invalid view_range value: {value!r}")
            value = parsed
        else:
            value = clean_argument(value)
        arguments[key] = value
    before = content[: match.start()].strip()
    after = content[match.end() :].strip()
    thought = "\n\n".join(part for part in [before, after] if part)
    if source_name == "execute_bash":
        name = "bash"
    elif source_name == "finish":
        name = "submit"
    elif source_name == "str_replace_editor":
        name = source_name
    else:
        raise ValueError(f"Unsupported source tool: {source_name}")
    allowed = {tool["function"]["name"] for tool in TOOLS}
    if name not in allowed:
        raise ValueError(f"Unsupported target tool: {name}")
    return thought, name, arguments


def tool_call_text(name, arguments):
    lines = ["<tool_call>", f"<function={name}>"]
    for key, value in arguments.items():
        if isinstance(value, (dict, list)):
            rendered = json.dumps(value, ensure_ascii=False)
        elif isinstance(value, bool):
            rendered = str(value).lower()
        elif value is None:
            rendered = "null"
        else:
            rendered = str(value)
        lines.extend([f"<parameter={key}>", rendered, "</parameter>"])
    lines.extend(["</function>", "</tool_call>"])
    return "\n".join(lines)


def normalize_paths(value, source_workspace):
    if not source_workspace or not value:
        return value
    if isinstance(value, str):
        return value.replace(source_workspace.rstrip("/"), "/testbed")
    if isinstance(value, list):
        return [normalize_paths(item, source_workspace) for item in value]
    if isinstance(value, dict):
        return {key: normalize_paths(item, source_workspace) for key, item in value.items()}
    return value


def make_record(source_messages, row_index, system_prompt):
    first_user = next((message["content"] for message in source_messages if message["role"] == "user"), None)
    if first_user is None:
        raise ValueError(f"Row {row_index} has no initial user message")
    problem = PROBLEM_PATTERN.search(first_user)
    if problem is None:
        raise ValueError(f"Row {row_index} has no PR description")
    workspace = WORKSPACE_PATTERN.search(first_user)
    source_workspace = workspace.group(1).strip() if workspace else ""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": INSTANCE_TEMPLATE.format(problem_statement=problem.group(1).strip())},
    ]
    pending = []
    call_count = 0
    observation_count = 0
    submit_count = 0
    for message in source_messages:
        role = message["role"]
        content = message["content"] or ""
        if role == "assistant":
            action = parse_action(content)
            if action is None:
                if content.strip():
                    pending.append(content.strip())
                continue
            thought, name, arguments = action
            thought = "\n\n".join(part for part in [*pending, thought] if part)
            pending.clear()
            arguments = normalize_paths(arguments, source_workspace)
            assistant_content = (thought + "\n\n" if thought else "") + tool_call_text(name, arguments)
            messages.append({"role": "assistant", "content": assistant_content})
            call_count += 1
            if name == "submit":
                submit_count += 1
            continue
        if role != "user":
            continue
        if CONTINUE_PROMPT in content:
            continue
        observation = OBSERVATION_PATTERN.match(content)
        if observation is not None:
            if not messages or messages[-1]["role"] != "assistant":
                raise ValueError(f"Row {row_index} has an observation without a preceding assistant action")
            body = content[observation.end() :].strip()
            body = normalize_paths(body, source_workspace)
            messages.append({"role": "user", "content": "<tool_response>\nOBSERVATION:\n" + body + "\n</tool_response>"})
            observation_count += 1
            continue
        if content == first_user:
            continue
        if content.strip():
            raise ValueError(f"Row {row_index} has an unrecognized user turn: {content[:120]!r}")
    if pending:
        thought = "\n\n".join(pending)
        messages.append({"role": "assistant", "content": thought + "\n\n" + tool_call_text("submit", {})})
        submit_count += 1
        call_count += 1
    if messages[-1]["role"] != "assistant":
        raise ValueError(f"Row {row_index} does not end with an assistant action")
    if submit_count > 1 or call_count == 0:
        raise ValueError(f"Row {row_index} has submit_count={submit_count}, call_count={call_count}")
    for index, message in enumerate(messages[1:]):
        expected = "user" if index % 2 == 0 else "assistant"
        if message["role"] != expected:
            raise ValueError(f"Row {row_index} has non-alternating roles at position {index + 1}")
    role_mapping = {"system": "system", "user": "human", "assistant": "gpt"}
    conversations = [{"from": role_mapping[message["role"]], "value": message["content"]} for message in messages]
    return {"conversations": conversations}, call_count, observation_count, submit_count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--replacements", type=Path, default=REPLACEMENTS)
    parser.add_argument("--dataset-name", default=DATASET_NAME)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table = parquet.read_table(args.source)
    rows = table.to_pylist()
    if not rows:
        raise ValueError("source parquet contains no rows")
    replacement_rows = [
        json.loads(line)
        for line in args.replacements.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    replacements_by_source_row = {
        int(row["source_row"]): row for row in replacement_rows
    }
    if len(replacements_by_source_row) != len(replacement_rows):
        raise ValueError("replacement manifest contains duplicate source_row values")
    if any(
        not 0 <= source_row < len(rows)
        for source_row in replacements_by_source_row
    ):
        raise ValueError("replacement manifest references an out-of-range source_row")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model_config = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
    model_max_length = int(model_config.max_position_embeddings)
    system_render = tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": ""}],
        tools=TOOLS,
        tokenize=False,
        add_generation_prompt=False,
    )
    system_start = "<|im_start|>system\n"
    system_end = "<|im_end|>\n<|im_start|>user\n"
    if not system_render.startswith(system_start) or system_end not in system_render:
        raise ValueError("Could not isolate the model's exact tool-aware system prompt")
    system_prompt = system_render[len(system_start) : system_render.index(system_end)]
    data_path = args.output_dir / f"{args.dataset_name}.jsonl"
    audit_path = args.output_dir / "audit.jsonl"
    lengths = []
    total_calls = 0
    total_observations = 0
    total_submits = 0
    watermarked = 0
    with data_path.open("w", encoding="utf-8") as data_file, audit_path.open("w", encoding="utf-8") as audit_file:
        for index, row in enumerate(rows):
            record, call_count, observation_count, submit_count = make_record(row["messages"], index, system_prompt)
            encoded = tokenizer.apply_chat_template(
                [{"role": {"system": "system", "human": "user", "gpt": "assistant"}[message["from"]], "content": message["value"]} for message in record["conversations"]],
                tokenize=True,
                add_generation_prompt=False,
            )
            token_ids = encoded["input_ids"] if hasattr(encoded, "keys") else encoded
            if hasattr(token_ids, "shape"):
                length = int(token_ids.shape[-1])
            elif token_ids and isinstance(token_ids[0], list):
                length = len(token_ids[0])
            else:
                length = len(token_ids)
            lengths.append(length)
            total_calls += call_count
            total_observations += observation_count
            total_submits += submit_count
            replacement = replacements_by_source_row.get(index)
            is_watermarked = replacement is not None
            watermarked += int(is_watermarked)
            data_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            audit_file.write(
                json.dumps(
                    {
                        "output_row": index,
                        "source_row": index,
                        "source_group": "watermarked" if is_watermarked else "original",
                        "watermark_record_id": (
                            replacement["record_id"] if replacement is not None else None
                        ),
                        "assistant_actions": call_count,
                        "tool_observations": observation_count,
                        "terminal_submit_calls": submit_count,
                        "token_length": length,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    dataset_info = {
        args.dataset_name: {
            "file_name": data_path.name,
            "formatting": "sharegpt",
            "columns": {"messages": "conversations"},
            "tags": {
                "role_tag": "from",
                "content_tag": "value",
                "user_tag": "human",
                "assistant_tag": "gpt",
                "observation_tag": "observation",
                "function_tag": "function_call",
                "system_tag": "system",
            },
        }
    }
    (args.output_dir / "dataset_info.json").write_text(
        json.dumps(dataset_info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    maximum = max(lengths)
    cutoff_len = ((maximum + 4095) // 4096) * 4096
    manifest = {
        "source": str(args.source.resolve()),
        "source_sha256": sha256(args.source),
        "replacements": str(args.replacements.resolve()),
        "replacements_sha256": sha256(args.replacements),
        "model": str(args.model.resolve()),
        "dataset_name": args.dataset_name,
        "rows": len(rows),
        "watermarked_rows": watermarked,
        "original_rows": len(rows) - watermarked,
        "assistant_action_calls": total_calls,
        "tool_observations": total_observations,
        "terminal_submit_calls": total_submits,
        "model_max_position_embeddings": model_max_length,
        "sequence_length_tokens": {
            "min": min(lengths),
            "p50": int(statistics.median(lengths)),
            "p90": sorted(lengths)[int(len(lengths) * 0.9) - 1],
            "p95": sorted(lengths)[int(len(lengths) * 0.95) - 1],
            "max": maximum,
        },
        "cutoff_len": cutoff_len,
        "truncation_required": maximum > model_max_length,
        "training_format": "SWE-agent ShareGPT messages with the exact local Qwen3-Coder tool-aware system prompt and native XML tool-call syntax",
        "terminal_response_policy": "Final summary text remains assistant content before the terminal submit tool call.",
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
