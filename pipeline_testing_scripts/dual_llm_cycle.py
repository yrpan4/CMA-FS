from __future__ import annotations

"""Dual-LLM TSP optimization loop on TSPLIB `eil51`.

This script keeps the Agent/Orchestrator collaboration style of the earlier
`claude_cycle_dual_llm.py`, but repurposes it for a single fixed TSP benchmark
that matches `cma_fs_final_colab.py`:

1. Load the TSPLIB `eil51` instance from embedded text.
2. Compute Euclidean distances and baseline tours.
3. Ask the Agent LLM to design a heuristic and generate `solve_tsp(points)`.
4. Validate the generated Python code for structure and safety.
5. Execute the solver in a child process with a timeout.
6. Compare its tour against the known optimum of `eil51` and against baselines.
7. Ask the Orchestrator LLM to assess the outcome and suggest the next focus.
8. Save every iteration artifact under unified `outputs/` categories.
"""

import argparse
import ast
import contextlib
import io
import json
import math
import multiprocessing as mp
import os
import queue
import re
import textwrap
import time
import traceback
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from statistics import fmean
from typing import Any, Dict, List, Optional, Sequence, Tuple

from result_store import ResultStore



# ============================================================
# Section 1: Configuration & constants
# ============================================================

# 配置区域 - 请在此处填写你的API密钥和模型信息
CONFIG = {
    "AGENT_API_KEY": "",  # REDACTED: Set via environment variable
    "AGENT_HOST_URL": "",  # REDACTED: Set via environment variable
    "AGENT_MODEL": "gpt-5-nano",
    "ORCHESTRATOR_API_KEY": "",  # REDACTED: Set via environment variable
    "ORCHESTRATOR_HOST_URL": "",  # REDACTED: Set via environment variable
    "ORCHESTRATOR_MODEL": "gpt-5.1",
    "ITERATIONS": 10,
    "REPAIR_ATTEMPTS": 3,
    "TIMEOUT_SECONDS": 20,
}

TSP_WORKFLOW_STEPS = [
    "Use one Agent to propose a concrete TSP heuristic and generate executable Python code.",
    "Require a deterministic solver function `solve_tsp(points)` with no external dependencies.",
    "Run the generated solver on the TSPLIB benchmark `eil51` used in cma_fs_final_colab.py.",
    "Score the heuristic by tour validity, gap to the known optimum, and runtime.",
    "Compare against Nearest Neighbor and Farthest Insertion baselines on the same instance.",
    "Use one Orchestrator to evaluate the results and coordinate the next heuristic change.",
]

DEFAULT_TASK = (
    "Design a deterministic Euclidean TSP heuristic for TSPLIB eil51 that returns a valid "
    "Hamiltonian cycle and improves over simple baselines when possible."
)

INSTANCE_NAME = "eil51"
OPTIMAL_EIL51 = 426.0

PROMPT_INTERACTIONS: List[Dict[str, Any]] = []
TOKEN_USAGE_RECORDS: List[Dict[str, Any]] = []

EIL51_TEXT = """NAME : eil51

COMMENT : 51-city problem (Christofides/Eilon)
TYPE : TSP
DIMENSION : 51
EDGE_WEIGHT_TYPE : EUC_2D
NODE_COORD_SECTION
 1 37 52
 2 49 49
 3 52 64
 4 20 26
 5 40 30
 6 21 47
 7 17 63
 8 31 62
 9 52 33
 10 51 21
 11 42 41
 12 31 32
 13 5 25
 14 12 42
 15 36 16
 16 52 41
 17 27 23
 18 17 33
 19 13 13
 20 57 58
 21 62 42
 22 42 57
 23 16 57
 24 8 52
 25 7 38
 26 27 68
 27 30 48
 28 43 67
 29 58 48
 30 58 27
 31 37 69
 32 38 46
 33 46 10
 34 61 33
 35 62 63
 36 63 69
 37 32 22
 38 45 35
 39 59 15
 40 5 6
 41 10 17
 42 21 10
 43 5 64
 44 30 15
 45 39 10
 46 32 39
 47 25 32
 48 25 55
 49 48 28
 50 56 37
 51 30 40
EOF"""

BANNED_IMPORT_ROOTS = {
    "subprocess",
    "socket",
    "http",
    "urllib",
    "requests",
    "pathlib",
    "pickle",
}
BANNED_CALL_NAMES = {
    "eval",
    "exec",
    "compile",
    "open",
    "input",
    "__import__",
    "system",
    "popen",
    "remove",
    "unlink",
    "rename",
    "replace",
    "rmtree",
    "startfile",
}


@dataclass
class LLMConfig:
    role: str
    api_key: str
    host_url: str
    model: str


@dataclass
class AgentProposal:
    heuristic_name: str
    design_rationale: str
    expected_behavior: str
    code: str
    raw_response: str


@dataclass
class ValidationResult:
    is_valid: bool
    errors: List[str]


@dataclass
class ExecutionResult:
    status: str
    returned: Optional[Dict[str, Any]]
    stdout: str
    error: str
    traceback_text: str


@dataclass
class ProjectContext:
    repo_root: str
    task: str
    workflow_steps: List[str]
    benchmark_summary: str


# ============================================================
# Section 2: Benchmark loading and scoring
# ============================================================


def load_tsp_from_text(tsp_text: str) -> List[Tuple[float, float]]:
    coords: List[Tuple[float, float]] = []
    in_section = False
    for raw_line in tsp_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("NODE_COORD_SECTION"):
            in_section = True
            continue
        if line.startswith("EOF") or line.startswith("DEMAND_SECTION"):
            break
        if in_section:
            parts = line.split()
            if len(parts) >= 3:
                coords.append((float(parts[1]), float(parts[2])))
    return coords



def euclidean_distance(a: Sequence[float], b: Sequence[float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])



def build_distance_matrix(points: Sequence[Sequence[float]]) -> List[List[float]]:
    n = len(points)
    return [
        [0.0 if i == j else euclidean_distance(points[i], points[j]) for j in range(n)]
        for i in range(n)
    ]



def tour_length(tour: Sequence[int], dist: Sequence[Sequence[float]]) -> float:
    n = len(tour)
    return sum(dist[tour[i]][tour[(i + 1) % n]] for i in range(n))



def validate_tour(tour: Any, n: int) -> Optional[str]:
    if not isinstance(tour, list):
        return f"solver returned {type(tour).__name__}, expected list"
    if len(tour) != n:
        return f"tour length {len(tour)} does not match n={n}"
    if any(not isinstance(node, int) for node in tour):
        return "tour must contain only integers"
    if sorted(tour) != list(range(n)):
        return "tour must be a permutation of 0..n-1"
    return None



def nearest_neighbor_tour(start: int, dist: Sequence[Sequence[float]]) -> List[int]:
    n = len(dist)
    visited = [False] * n
    tour = [start]
    visited[start] = True
    for _ in range(n - 1):
        current = tour[-1]
        best_node = -1
        best_dist = float("inf")
        for candidate in range(n):
            if not visited[candidate] and dist[current][candidate] < best_dist:
                best_dist = dist[current][candidate]
                best_node = candidate
        tour.append(best_node)
        visited[best_node] = True
    return tour



def farthest_insertion_tour(dist: Sequence[Sequence[float]]) -> List[int]:
    n = len(dist)
    farthest_pair = (0, 1)
    farthest_value = -1.0
    for i in range(n):
        for j in range(i + 1, n):
            if dist[i][j] > farthest_value:
                farthest_value = dist[i][j]
                farthest_pair = (i, j)

    i, j = farthest_pair
    tour = [i, j]
    in_tour = {i, j}
    remaining = set(range(n)) - in_tour

    while remaining:
        farthest_node = max(
            remaining,
            key=lambda node: min(dist[node][in_node] for in_node in tour),
        )
        best_pos = 1
        best_cost = float("inf")
        for pos in range(len(tour)):
            a = tour[pos]
            b = tour[(pos + 1) % len(tour)]
            insertion_cost = dist[a][farthest_node] + dist[farthest_node][b] - dist[a][b]
            if insertion_cost < best_cost:
                best_cost = insertion_cost
                best_pos = pos + 1
        tour.insert(best_pos, farthest_node)
        in_tour.add(farthest_node)
        remaining.remove(farthest_node)
    return tour



def build_benchmark_suite() -> List[Dict[str, Any]]:
    points = load_tsp_from_text(EIL51_TEXT)
    dist = build_distance_matrix(points)
    nn_tour = nearest_neighbor_tour(0, dist)
    fi_tour = farthest_insertion_tour(dist)
    nn_length = tour_length(nn_tour, dist)
    fi_length = tour_length(fi_tour, dist)
    best_baseline_length = min(nn_length, fi_length)
    return [
        {
            "name": INSTANCE_NAME,
            "n": len(points),
            "points": [[x, y] for x, y in points],
            "optimal_length": OPTIMAL_EIL51,
            "baseline_nn_length": round(nn_length, 6),
            "baseline_nn_gap_pct": round(((nn_length - OPTIMAL_EIL51) / OPTIMAL_EIL51) * 100.0, 6),
            "baseline_fi_length": round(fi_length, 6),
            "baseline_fi_gap_pct": round(((fi_length - OPTIMAL_EIL51) / OPTIMAL_EIL51) * 100.0, 6),
            "baseline_best_length": round(best_baseline_length, 6),
            "baseline_best_gap_pct": round(
                ((best_baseline_length - OPTIMAL_EIL51) / OPTIMAL_EIL51) * 100.0, 6
            ),
        }
    ]



def build_benchmark_summary(suite: Sequence[Dict[str, Any]]) -> str:
    lines: List[str] = []
    for case in suite:
        lines.append(
            "- {name}: n={n}, known_optimum={opt:.1f}, NN_gap={nn_gap:.2f}%, FI_gap={fi_gap:.2f}%, best_baseline_gap={best_gap:.2f}%".format(
                name=case["name"],
                n=case["n"],
                opt=case["optimal_length"],
                nn_gap=case["baseline_nn_gap_pct"],
                fi_gap=case["baseline_fi_gap_pct"],
                best_gap=case["baseline_best_gap_pct"],
            )
        )
    return "\n".join(lines)


# ============================================================
# Section 3: OpenAI-compatible API client
# ============================================================


class OpenAICompatClient:
    def __init__(self, config: LLMConfig, timeout: int = 180):
        if not config.api_key:
            raise ValueError(f"{config.role} missing api_key")
        self.config = config
        self.timeout = timeout
        self.chat_url = self._normalize_base_url(config.host_url)

    @staticmethod
    def _normalize_base_url(host_url: str) -> str:
        base = host_url.rstrip("/")
        if not base.endswith("/v1"):
            base = base + "/v1"
        return base + "/chat/completions"

    def chat(
        self,
        messages: List[Dict[str, str]],
        stage: str = "unknown",
        iteration: int = 0,
        attempt: int = 0,
    ) -> str:
        payload = {"model": self.config.model, "messages": messages}
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.chat_url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.config.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as response:
                raw = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"{self.config.role} HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"{self.config.role} connection error: {exc}") from exc

        data = json.loads(raw)
        text = self._extract_text(data)
        usage = data.get("usage") or {}
        usage_record = {
            "role": self.config.role,
            "stage": stage,
            "iteration": iteration,
            "attempt": attempt,
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "total_tokens": usage.get("total_tokens"),
            "ts": datetime.now().isoformat(timespec="seconds"),
        }
        TOKEN_USAGE_RECORDS.append(usage_record)
        PROMPT_INTERACTIONS.append(
            {
                "role": self.config.role,
                "stage": stage,
                "iteration": iteration,
                "attempt": attempt,
                "messages": messages,
                "response": text,
                "usage": usage_record,
            }
        )
        return text


    @staticmethod
    def _extract_text(data: Dict[str, Any]) -> str:
        choices = data.get("choices") or []
        if not choices:
            return json.dumps(data, ensure_ascii=False)
        message = choices[0].get("message") or {}
        content = message.get("content", "")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: List[str] = []
            for item in content:
                if isinstance(item, dict):
                    if item.get("type") == "text":
                        parts.append(item.get("text", ""))
                    elif "text" in item:
                        parts.append(str(item["text"]))
                else:
                    parts.append(str(item))
            return "\n".join(part for part in parts if part)
        return str(content)


# ============================================================
# Section 4: Validation and execution helpers
# ============================================================


def extract_json_object(text: str) -> Dict[str, Any]:
    text = text.strip()
    for pattern in (r"```json\s*([\s\S]*?)```", r"```\s*([\s\S]*?)```"):
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            candidate = match.group(1).strip()
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                pass

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    if start == -1:
        raise ValueError("response does not contain a JSON object")

    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        else:
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start : index + 1]
                    return json.loads(candidate)
    raise ValueError("unable to extract a balanced JSON object")



def validate_generated_code(code: str) -> ValidationResult:
    errors: List[str] = []
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return ValidationResult(False, [f"SyntaxError: {exc}"])

    solver_func: Optional[ast.FunctionDef] = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "solve_tsp":
            solver_func = node
            break

    if solver_func is None:
        errors.append("missing function solve_tsp(points)")
    elif len(solver_func.args.args) != 1 or solver_func.args.args[0].arg != "points":
        errors.append("solve_tsp must accept exactly one argument named points")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in BANNED_IMPORT_ROOTS:
                    errors.append(f"banned import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root = node.module.split(".")[0]
                if root in BANNED_IMPORT_ROOTS:
                    errors.append(f"banned import: {node.module}")
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id in BANNED_CALL_NAMES:
                errors.append(f"banned call: {func.id}()")
            elif isinstance(func, ast.Attribute) and func.attr in BANNED_CALL_NAMES:
                errors.append(f"banned call: .{func.attr}()")

    return ValidationResult(not errors, errors)



def validate_agent_response(raw_response: str) -> AgentProposal:
    payload = extract_json_object(raw_response)
    required_keys = ["heuristic_name", "design_rationale", "expected_behavior", "code"]
    missing = [key for key in required_keys if key not in payload]
    if missing:
        raise ValueError(f"agent response missing keys: {missing}")
    return AgentProposal(
        heuristic_name=str(payload["heuristic_name"]).strip(),
        design_rationale=str(payload["design_rationale"]).strip(),
        expected_behavior=str(payload["expected_behavior"]).strip(),
        code=str(payload["code"]),
        raw_response=raw_response,
    )



def _child_run_solver(code: str, suite: List[Dict[str, Any]], result_queue: Any) -> None:
    stdout_buffer = io.StringIO()
    namespace: Dict[str, Any] = {"__name__": "__generated_tsp_solver__"}
    try:
        with contextlib.redirect_stdout(stdout_buffer):
            exec(code, namespace)
        solver = namespace.get("solve_tsp")
        if not callable(solver):
            result_queue.put(
                {
                    "status": "exec_error",
                    "returned": None,
                    "stdout": stdout_buffer.getvalue(),
                    "error": "solve_tsp not defined after exec",
                    "traceback_text": "",
                }
            )
            return

        case_results: List[Dict[str, Any]] = []
        total_runtime = 0.0
        gaps: List[float] = []
        best_baseline_deltas: List[float] = []
        baseline_not_worse_count = 0

        for case in suite:
            points = [tuple(point) for point in case["points"]]
            dist = build_distance_matrix(points)
            start = time.perf_counter()
            with contextlib.redirect_stdout(stdout_buffer):
                tour = solver(points)
            runtime_sec = time.perf_counter() - start
            total_runtime += runtime_sec

            validation_error = validate_tour(tour, len(points))
            if validation_error:
                result_queue.put(
                    {
                        "status": "exec_error",
                        "returned": None,
                        "stdout": stdout_buffer.getvalue(),
                        "error": f"{case['name']}: {validation_error}",
                        "traceback_text": "",
                    }
                )
                return

            heuristic_length = tour_length(tour, dist)
            optimal_length = float(case["optimal_length"])
            baseline_best_length = float(case["baseline_best_length"])
            gap_pct = ((heuristic_length - optimal_length) / optimal_length) * 100.0
            vs_best_baseline_delta_pct = (
                (baseline_best_length - heuristic_length) / baseline_best_length
            ) * 100.0
            if heuristic_length <= baseline_best_length + 1e-9:
                baseline_not_worse_count += 1

            gaps.append(gap_pct)
            best_baseline_deltas.append(vs_best_baseline_delta_pct)
            case_results.append(
                {
                    "name": case["name"],
                    "n": case["n"],
                    "optimal_length": round(optimal_length, 6),
                    "baseline_nn_length": round(float(case["baseline_nn_length"]), 6),
                    "baseline_fi_length": round(float(case["baseline_fi_length"]), 6),
                    "baseline_best_length": round(baseline_best_length, 6),
                    "heuristic_length": round(heuristic_length, 6),
                    "gap_pct": round(gap_pct, 6),
                    "vs_best_baseline_delta_pct": round(vs_best_baseline_delta_pct, 6),
                    "runtime_sec": round(runtime_sec, 6),
                    "tour": tour,
                }
            )

        summary = {
            "case_count": len(case_results),
            "valid_case_count": len(case_results),
            "baseline_not_worse_count": baseline_not_worse_count,
            "avg_gap_pct": round(fmean(gaps), 6),
            "max_gap_pct": round(max(gaps), 6),
            "avg_vs_best_baseline_delta_pct": round(fmean(best_baseline_deltas), 6),
            "total_runtime_sec": round(total_runtime, 6),
        }
        result_queue.put(
            {
                "status": "ok",
                "returned": {
                    "title": f"{INSTANCE_NAME}_generated_heuristic_eval",
                    "status": "ok",
                    "summary": summary,
                    "cases": case_results,
                },
                "stdout": stdout_buffer.getvalue(),
                "error": "",
                "traceback_text": "",
            }
        )
    except Exception as exc:  # noqa: BLE001
        result_queue.put(
            {
                "status": "exec_error",
                "returned": None,
                "stdout": stdout_buffer.getvalue(),
                "error": str(exc),
                "traceback_text": traceback.format_exc(),
            }
        )



def execute_generated_solver(
    code: str,
    suite: List[Dict[str, Any]],
    timeout_seconds: int,
) -> ExecutionResult:
    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()
    process = ctx.Process(target=_child_run_solver, args=(code, suite, result_queue))
    process.start()
    process.join(timeout_seconds)

    if process.is_alive():
        process.terminate()
        process.join(5)
        return ExecutionResult(
            status="timeout",
            returned=None,
            stdout="",
            error=f"generated solver exceeded timeout of {timeout_seconds} seconds",
            traceback_text="",
        )

    try:
        payload = result_queue.get_nowait()
    except queue.Empty:
        return ExecutionResult(
            status="exec_error",
            returned=None,
            stdout="",
            error="generated solver exited without returning a result",
            traceback_text="",
        )

    return ExecutionResult(
        status=str(payload.get("status", "exec_error")),
        returned=payload.get("returned"),
        stdout=str(payload.get("stdout", "")),
        error=str(payload.get("error", "")),
        traceback_text=str(payload.get("traceback_text", "")),
    )


# ============================================================
# Section 5: Agent and Orchestrator prompts
# ============================================================

AGENT_SYSTEM = textwrap.dedent(
    """
    You are the Agent in a dual-LLM TSP optimization workflow.
    You must combine heuristic design and Python code generation.

    Return STRICT JSON only with these keys:
    - heuristic_name
    - design_rationale
    - expected_behavior
    - code

    The value of `code` must be a complete Python source string that defines:
        solve_tsp(points)

    Hard constraints:
    1. Deterministic only. No randomness, no file I/O, no network I/O.
    2. Use only Python stdlib.
    3. Return a Hamiltonian cycle as a list of distinct vertex indices.
    4. The code is evaluated on TSPLIB eil51, but should still work on general Euclidean point sets.
    5. Prefer constructive Euclidean TSP heuristics plus lightweight local improvement.
    6. Keep the code compact, readable, and robust.
    7. Do not use markdown fences.
    """
).strip()


ORCHESTRATOR_SYSTEM = textwrap.dedent(
    """
    You are the Orchestrator in a dual-LLM TSP workflow.
    Evaluate the Agent's heuristic proposal using the eil51 benchmark results.

    Return STRICT JSON only with these keys:
    - decision
    - assessment
    - strengths
    - weaknesses
    - feedback_for_agent
    - next_focus

    Keep the feedback concrete and short.
    Do not use markdown fences.
    """
).strip()



def build_agent_messages(project: ProjectContext, feedback: str = "") -> List[Dict[str, str]]:
    workflow = "\n".join(f"- {step}" for step in project.workflow_steps)
    user_prompt = textwrap.dedent(
        f"""
        Repository root: {project.repo_root}
        Task: {project.task}

        Workflow summary:
        {workflow}

        Benchmark instance:
        {project.benchmark_summary}

        Objective:
        - Minimize gap to the known optimum 426 on TSPLIB eil51.
        - Try to beat or match the stronger of the NN/FI baselines.
        - Keep runtime reasonable for a 51-city instance.
        - Always return a valid Hamiltonian cycle.

        Implementation rules:
        - Define solve_tsp(points).
        - Input: points is a list of [x, y] coordinate pairs.
        - Output: a list of vertex indices of length n.
        - Use only Python stdlib.
        - Do not read or write files.
        - Do not use randomness.
        - Good patterns include nearest-neighbor variants, insertion heuristics, candidate lists, and bounded 2-opt.
        - Avoid extremely expensive exhaustive search.

        Previous feedback to address:
        {feedback or 'None'}
        """
    ).strip()
    return [
        {"role": "system", "content": AGENT_SYSTEM},
        {"role": "user", "content": user_prompt},
    ]



def build_orchestrator_messages(
    project: ProjectContext,
    proposal: AgentProposal,
    validation: ValidationResult,
    execution: ExecutionResult,
) -> List[Dict[str, str]]:
    user_prompt = textwrap.dedent(
        f"""
        Task: {project.task}

        Agent proposal:
        - heuristic_name: {proposal.heuristic_name}
        - design_rationale: {proposal.design_rationale}
        - expected_behavior: {proposal.expected_behavior}

        Validation:
        {json.dumps(asdict(validation), ensure_ascii=False, indent=2)}

        Execution:
        {json.dumps(asdict(execution), ensure_ascii=False, indent=2)}

        Judge whether the heuristic is usable on eil51, how it compares with the baselines and known optimum, and what the next iteration should change.
        """
    ).strip()
    return [
        {"role": "system", "content": ORCHESTRATOR_SYSTEM},
        {"role": "user", "content": user_prompt},
    ]


# ============================================================
# Section 6: Dual-LLM iteration runner
# ============================================================


def run_iteration(
    iteration_index: int,
    project: ProjectContext,
    suite: List[Dict[str, Any]],
    agent_client: OpenAICompatClient,
    orchestrator_client: OpenAICompatClient,
    repair_attempts: int,
    timeout_seconds: int,
) -> Dict[str, Any]:
    iteration_start = time.perf_counter()
    feedback = ""
    attempts: List[Dict[str, Any]] = []

    for attempt_index in range(1, repair_attempts + 1):
        print(f"[iteration {iteration_index}] agent attempt {attempt_index}: requesting proposal...", flush=True)
        agent_raw = agent_client.chat(
            build_agent_messages(project, feedback),
            stage="agent_generation",
            iteration=iteration_index,
            attempt=attempt_index,
        )

        print(f"[iteration {iteration_index}] agent attempt {attempt_index}: proposal received", flush=True)
        attempt_record: Dict[str, Any] = {
            "attempt": attempt_index,
            "feedback_in": feedback,
            "agent_raw": agent_raw,
        }

        try:
            proposal = validate_agent_response(agent_raw)
        except Exception as exc:  # noqa: BLE001
            feedback = (
                "Your previous response was not valid JSON with the required keys. "
                f"Fix this exact issue: {exc}"
            )
            attempt_record["proposal_parse_error"] = str(exc)
            attempts.append(attempt_record)
            continue

        validation = validate_generated_code(proposal.code)
        attempt_record["proposal"] = asdict(proposal)
        attempt_record["validation"] = asdict(validation)

        if not validation.is_valid:
            feedback = (
                "Your generated code failed validation. Fix these issues exactly: "
                + "; ".join(validation.errors)
            )
            attempts.append(attempt_record)
            continue

        print(f"[iteration {iteration_index}] agent attempt {attempt_index}: executing generated solver...", flush=True)
        execution = execute_generated_solver(proposal.code, suite, timeout_seconds)
        print(
            f"[iteration {iteration_index}] agent attempt {attempt_index}: execution finished with status={execution.status}",
            flush=True,
        )
        attempt_record["execution"] = asdict(execution)

        if execution.status != "ok":
            compact_error = execution.error or execution.traceback_text or "unknown execution failure"
            feedback = (
                "Your generated solver raised an execution error or timeout. "
                f"Please fix it: {compact_error}"
            )
            attempts.append(attempt_record)
            continue

        print(f"[iteration {iteration_index}] agent attempt {attempt_index}: requesting orchestrator evaluation...", flush=True)
        orchestrator_raw = orchestrator_client.chat(
            build_orchestrator_messages(project, proposal, validation, execution),
            stage="orchestrator_evaluation",
            iteration=iteration_index,
            attempt=attempt_index,
        )

        print(f"[iteration {iteration_index}] agent attempt {attempt_index}: orchestrator evaluation received", flush=True)

        try:
            orchestrator_payload = extract_json_object(orchestrator_raw)
        except Exception:  # noqa: BLE001
            orchestrator_payload = {
                "decision": "accept_with_unparsed_feedback",
                "assessment": orchestrator_raw.strip(),
                "strengths": [],
                "weaknesses": ["Orchestrator JSON could not be parsed."],
                "feedback_for_agent": "Tighten the orchestrator output format.",
                "next_focus": "Preserve strict JSON formatting.",
            }

        attempt_record["orchestrator_raw"] = orchestrator_raw
        attempt_record["orchestrator"] = orchestrator_payload
        attempts.append(attempt_record)

        iter_usage = [
            rec for rec in TOKEN_USAGE_RECORDS
            if rec.get("iteration") == iteration_index and isinstance(rec.get("total_tokens"), int)
        ]
        iter_token_total = sum(int(rec["total_tokens"]) for rec in iter_usage)
        iteration_total_time_s = round(time.perf_counter() - iteration_start, 6)

        returned = execution.returned or {}
        summary = returned.get("summary") or {}

        return {
            "iteration": iteration_index,
            "status": "success",
            "iteration_total_time_s": iteration_total_time_s,
            "benchmark_suite": suite,
            "attempts": attempts,
            "final_proposal": asdict(proposal),
            "final_validation": asdict(validation),
            "final_execution": asdict(execution),
            "orchestrator": orchestrator_payload,
            "evaluation_metrics": {
                "distance_to_optimal_pct": summary.get("avg_gap_pct"),
                "token_usage_per_dialog": [rec for rec in TOKEN_USAGE_RECORDS if rec.get("iteration") == iteration_index],
                "token_usage_per_iteration_total": iter_token_total if iter_usage else None,
                "iteration_total_time_s": iteration_total_time_s,
                "algorithm_reproducibility": 1.0,
                "code_conciseness": round(1.0 / max(len(proposal.code), 1), 8),
                "duplicate_reject_rate": 0.0,
                "execution_failure_rate": 0.0,
            },
        }


    failed_attempts = len(attempts)
    iteration_total_time_s = round(time.perf_counter() - iteration_start, 6)
    return {
        "iteration": iteration_index,
        "status": "failed",
        "iteration_total_time_s": iteration_total_time_s,
        "benchmark_suite": suite,
        "attempts": attempts,
        "error": f"all {repair_attempts} repair attempts failed",
        "evaluation_metrics": {
            "distance_to_optimal_pct": None,
            "token_usage_per_dialog": [rec for rec in TOKEN_USAGE_RECORDS if rec.get("iteration") == iteration_index],
            "token_usage_per_iteration_total": None,
            "iteration_total_time_s": iteration_total_time_s,
            "algorithm_reproducibility": 0.0,
            "code_conciseness": None,
            "duplicate_reject_rate": 0.0,
            "execution_failure_rate": 1.0 if failed_attempts > 0 else None,
        },
    }



# ============================================================
# Section 7: Session persistence & reporting
# ============================================================


def print_workflow_and_benchmarks(project: ProjectContext) -> None:
    print("=== TSP Dual-LLM Workflow Summary ===")
    for idx, step in enumerate(project.workflow_steps, start=1):
        print(f"{idx}. {step}")
    print()
    print("=== Benchmark Instance ===")
    print(project.benchmark_summary)
    print()



def print_iteration_summary(result: Dict[str, Any], solver_data_path: Path) -> None:
    print(f"Iteration status : {result['status']}")
    print(f"Solver data saved: {solver_data_path}")
    print(f"Repair attempts  : {len(result.get('attempts', []))}")
    print(f"Iteration time(s): {result.get('iteration_total_time_s', '<missing>')}")
    if result["status"] != "success":
        print(f"Error            : {result.get('error', 'unknown error')}")
        return

    proposal = result["final_proposal"]
    execution = result["final_execution"]
    returned = execution.get("returned") or {}
    summary = returned.get("summary") or {}
    first_case = (returned.get("cases") or [{}])[0]
    print(f"Heuristic name   : {proposal.get('heuristic_name', '<missing>')}")
    print(f"Instance         : {first_case.get('name', INSTANCE_NAME)}")
    print(f"Tour length      : {first_case.get('heuristic_length', '<missing>')}")
    print(f"Gap pct          : {summary.get('avg_gap_pct', '<missing>')}")
    print(f"Vs best baseline : {summary.get('avg_vs_best_baseline_delta_pct', '<missing>')}%")
    print(f"Runtime sec      : {summary.get('total_runtime_sec', '<missing>')}")
    orchestrator = result.get("orchestrator", {})
    print(f"Orchestrator     : {orchestrator.get('decision', '<missing>')}")
    print(f"Assessment       : {orchestrator.get('assessment', '<missing>')}")
    print(f"Next focus       : {orchestrator.get('next_focus', '<missing>')}")


# ============================================================
# Section 8: CLI entry point
# ============================================================


def resolve_config(
    role: str,
    api_key: Optional[str],
    host_url: Optional[str],
    model: Optional[str],
) -> LLMConfig:
    upper = role.upper()
    shared_api = CONFIG.get("API_KEY", "")
    shared_host = CONFIG.get("HOST_URL", "")
    shared_model = CONFIG.get("MODEL", "gpt-5-nano")
    return LLMConfig(
        role=role,
        api_key=api_key or CONFIG.get(f"{upper}_API_KEY", "") or shared_api,
        host_url=host_url or CONFIG.get(f"{upper}_HOST_URL", "") or shared_host,
        model=model or CONFIG.get(f"{upper}_MODEL", "") or shared_model,
    )



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dual-LLM TSP optimization loop on eil51")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="repository root (default: parent of this script)",
    )

    parser.add_argument("--task", type=str, default=DEFAULT_TASK)
    parser.add_argument("--iterations", type=int, default=CONFIG.get("ITERATIONS", 1))
    parser.add_argument("--repair-attempts", type=int, default=CONFIG.get("REPAIR_ATTEMPTS", 3))
    parser.add_argument("--timeout-seconds", type=int, default=CONFIG.get("TIMEOUT_SECONDS", 45))

    parser.add_argument("--agent-api-key", type=str, default=None)
    parser.add_argument("--agent-host-url", type=str, default=None)
    parser.add_argument("--agent-model", type=str, default=None)

    parser.add_argument("--orchestrator-api-key", type=str, default=None)
    parser.add_argument("--orchestrator-host-url", type=str, default=None)
    parser.add_argument("--orchestrator-model", type=str, default=None)
    return parser.parse_args()



def main() -> int:
    mp.freeze_support()
    args = parse_args()
    repo_root = args.repo_root.resolve()

    agent_config = resolve_config(
        role="agent",
        api_key=args.agent_api_key,
        host_url=args.agent_host_url,
        model=args.agent_model,
    )
    orchestrator_config = resolve_config(
        role="orchestrator",
        api_key=args.orchestrator_api_key,
        host_url=args.orchestrator_host_url,
        model=args.orchestrator_model,
    )

    suite = build_benchmark_suite()
    project = ProjectContext(
        repo_root=str(repo_root),
        task=args.task,
        workflow_steps=TSP_WORKFLOW_STEPS,
        benchmark_summary=build_benchmark_summary(suite),
    )

    print("=== Dual LLM Config ===")
    print(f"Agent model        : {agent_config.model}")
    print(f"Agent host         : {agent_config.host_url}")
    print(f"Orchestrator model : {orchestrator_config.model}")
    print(f"Orchestrator host  : {orchestrator_config.host_url}")
    print(f"Iterations         : {args.iterations}")
    print(f"Repair attempts    : {args.repair_attempts}")
    print(f"Timeout seconds    : {args.timeout_seconds}")
    print()

    print_workflow_and_benchmarks(project)

    agent_client = OpenAICompatClient(agent_config)
    orchestrator_client = OpenAICompatClient(orchestrator_config)

    store = ResultStore(script_name="dual_llm_cycle", base_dir=Path(__file__).resolve().parent / "outputs")
    store.save_run_meta({"note": "暂不直接出图，仅保存绘图所需数据"})

    for iteration_index in range(1, args.iterations + 1):
        print(f"=== Iteration {iteration_index}/{args.iterations} ===", flush=True)
        result = run_iteration(
            iteration_index=iteration_index,
            project=project,
            suite=suite,
            agent_client=agent_client,
            orchestrator_client=orchestrator_client,
            repair_attempts=args.repair_attempts,
            timeout_seconds=args.timeout_seconds,
        )
        # 执行日志
        store.save_text(
            "execution_logs",
            f"iteration_{iteration_index:02d}_log",
            f"status={result.get('status')}\nrun_root={store.run_root}\n",
        )

        # 算法（dual按要求留空）
        store.save_json(
            "algorithms",
            f"iteration_{iteration_index:02d}_algorithm_placeholder",
            {"algorithm_overview": "", "algorithm_steps": []},
        )

        # 纯代码（本次迭代所有生成代码）
        all_codes = []
        for attempt in result.get("attempts", []):
            proposal = attempt.get("proposal") or {}
            if proposal.get("code"):
                all_codes.append(
                    {
                        "attempt": attempt.get("attempt"),
                        "code": proposal.get("code"),
                    }
                )
        store.save_json(
            "pure_code",
            f"iteration_{iteration_index:02d}_all_generated_codes",
            {"iteration": iteration_index, "codes": all_codes},
        )

        # 代码求解结果数据
        solver_data_path = store.save_json("solver_data", f"iteration_{iteration_index:02d}_solver_data", result)

        print_iteration_summary(result, solver_data_path)

        # prompt交互
        iter_prompts = [x for x in PROMPT_INTERACTIONS if x.get("iteration") == iteration_index]
        iter_tokens = [x for x in TOKEN_USAGE_RECORDS if x.get("iteration") == iteration_index]
        store.save_json(
            "prompt_interactions",
            f"iteration_{iteration_index:02d}_prompt_and_response",
            {"interactions": iter_prompts, "token_usage": iter_tokens},
        )

        # 评估记录
        store.save_json(
            "evaluations",
            f"iteration_{iteration_index:02d}_evaluation_metrics",
            result.get("evaluation_metrics") or {},
        )

        # 绘图数据（仅保存）
        eval_m = result.get("evaluation_metrics") or {}
        store.save_json(
            "plot_data",
            f"iteration_{iteration_index:02d}_plot_ready_data",
            {
                "distance_to_optimal_pct": eval_m.get("distance_to_optimal_pct"),
                "token_usage_per_iteration_total": eval_m.get("token_usage_per_iteration_total"),
                "iteration_total_time_s": eval_m.get("iteration_total_time_s"),
            },
        )

        print(f"Outputs saved under: {store.run_root}")
        print()
        if result["status"] != "success":
            return 1

    print("All requested iterations completed successfully.")
    return 0



if __name__ == "__main__":
    raise SystemExit(main())
