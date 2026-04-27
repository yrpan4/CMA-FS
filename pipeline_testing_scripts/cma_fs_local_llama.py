# -*- coding: utf-8 -*-
"""
CMA-FS Local GGUF Test Script

参考 cma_fs.py，但把代码生成器替换为本地 GGUF。
关键约束：
1) 模型只加载一次（节省迭代时间）
2) 每次迭代调用都无状态（不携带历史会话）
3) 提示词针对小模型收敛，避免复杂输出
"""

# 手动修改以下大写全局变量，然后按需拼接命令行参数运行
EXAMPLE_MODEL_PATH = r""
EXAMPLE_N_GPU_LAYERS = -1  # CPU模式：0，GPU模式：-1
EXAMPLE_MAX_ITERATIONS = 20
EXAMPLE_CLI_ARGS = (
    f"--model-path {EXAMPLE_MODEL_PATH} "
    f"--n-gpu-layers {EXAMPLE_N_GPU_LAYERS} "
    f"--max-iterations {EXAMPLE_MAX_ITERATIONS}"
)



import argparse
import ast
import difflib
import json
import os
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from result_store import ResultStore

try:
    from llama_cpp import Llama
except Exception:  # pragma: no cover
    Llama = None


np.random.seed(42)
PROMPT_INTERACTIONS: List[Dict[str, Any]] = []
TOKEN_USAGE_RECORDS: List[Dict[str, Any]] = []


# -----------------------------
# Core utilities (from CMS-FS)
# -----------------------------
class TSPLoader:
    @staticmethod
    def load_tsp_from_text(tsp_text: str) -> Tuple[np.ndarray, int]:
        coords: List[List[float]] = []
        in_section = False
        for line in tsp_text.splitlines():
            line = line.strip()
            if line.startswith("NODE_COORD_SECTION"):
                in_section = True
                continue
            if line.startswith("EOF") or line.startswith("DEMAND_SECTION"):
                break
            if in_section and line:
                parts = line.split()
                if len(parts) >= 3:
                    coords.append([float(parts[1]), float(parts[2])])
        coordinates = np.array(coords)
        return coordinates, len(coordinates)


class DistanceCalculator:
    @staticmethod
    def euclidean_distance_matrix(coords: np.ndarray) -> np.ndarray:
        diff = coords[:, np.newaxis, :] - coords[np.newaxis, :, :]
        return np.sqrt((diff ** 2).sum(axis=-1))

    @staticmethod
    def tour_distance(tour: List[int], dist_matrix: np.ndarray) -> float:
        total = sum(dist_matrix[tour[i], tour[i + 1]] for i in range(len(tour) - 1))
        return float(total + dist_matrix[tour[-1], tour[0]])


class SolutionEvaluator:
    @staticmethod
    def evaluate(tour: List[int], dist_matrix: np.ndarray, best_known: float) -> Dict[str, Any]:
        total = DistanceCalculator.tour_distance(tour, dist_matrix)
        gap = (total - best_known) / best_known * 100.0
        valid = len(set(tour)) == len(tour)
        return {
            "total_distance": round(total, 2),
            "best_known": best_known,
            "gap_pct": round(gap, 2),
            "is_valid": valid,
            "n_cities": len(tour),
        }


class CodeValidator:
    REQUIRED_FUNC = "select_next_node"
    REQUIRED_ARGS = ["current_node", "unvisited_nodes", "distance_matrix"]

    @classmethod
    def validate_syntax(cls, code: str) -> Tuple[bool, str]:
        try:
            ast.parse(code)
            return True, ""
        except SyntaxError as e:
            return False, f"SyntaxError: {e}"

    @classmethod
    def validate_signature(cls, code: str) -> Tuple[bool, str]:
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return False, "Syntax error prevents signature check"

        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == cls.REQUIRED_FUNC:
                args = [a.arg for a in node.args.args]
                missing = [a for a in cls.REQUIRED_ARGS if a not in args]
                if missing:
                    return False, f"Missing args: {missing}"
                return True, ""
        return False, f"Function `{cls.REQUIRED_FUNC}` not found"

    @classmethod
    def validate_no_free_vars(cls, code: str) -> Tuple[bool, str]:
        ns = {"np": np}
        try:
            exec(code, ns)
        except Exception as e:
            return False, f"Exec error: {e}"

        fn = ns.get("select_next_node")
        if fn is None:
            return True, ""

        dummy_dist = np.array([[0, 1, 2], [1, 0, 1], [2, 1, 0]], dtype=float)
        try:
            # Test 1: Normal case with multiple unvisited nodes
            result = fn(0, np.array([1, 2], dtype=np.int32), dummy_dist)
            # 安全地检查返回类型
            try:
                # 处理可能返回数组的情况
                if isinstance(result, np.ndarray):
                    if result.size == 0:
                        return False, f"Function returned empty array"
                    result = int(result.flat[0])
                else:
                    result = int(result)
                # 验证返回值在合理范围内
                if not (-1 <= result <= 2):
                    return False, f"Return value {result} out of valid range"
            except (TypeError, ValueError) as e:
                return False, f"Function returned non-convertible value: {type(result)}"
            
            # Test 2: Empty unvisited nodes
            result_empty = fn(0, np.array([], dtype=np.int32), dummy_dist)
            try:
                if isinstance(result_empty, np.ndarray):
                    if result_empty.size == 0:
                        return False, f"Function returned empty array on empty input"
                    result_empty = int(result_empty.flat[0])
                else:
                    result_empty = int(result_empty)
                if result_empty != -1:
                    return False, f"Empty unvisited should return -1, got {result_empty}"
            except (TypeError, ValueError) as e:
                return False, f"Function returned non-convertible value on empty: {type(result_empty)}"
        except Exception as e:
            return False, f"Runtime error on dummy input: {str(e)}"

        return True, ""

    @classmethod
    def validate_all(cls, code: str) -> Dict[str, Any]:
        errors: List[str] = []
        ok1, msg1 = cls.validate_syntax(code)
        if not ok1:
            errors.append(msg1)
        ok2, msg2 = cls.validate_signature(code)
        if not ok2:
            errors.append(msg2)
        if ok1 and ok2:
            ok3, msg3 = cls.validate_no_free_vars(code)
            if not ok3:
                errors.append(msg3)
        return {"is_valid": len(errors) == 0, "errors": errors}


class DuplicateDetector:
    @staticmethod
    def similarity(code_a: str, code_b: str) -> float:
        return difflib.SequenceMatcher(None, code_a, code_b).ratio()

    @staticmethod
    def is_duplicate(new_code: str, existing: List[Any], threshold: float = 0.8) -> Tuple[bool, float, int]:
        """Check if code is duplicate (backward compatible with string and dict inputs)."""
        if not existing:
            return False, 0.0, -1
        # Handle both string and dict inputs
        codes = [item if isinstance(item, str) else item['code'] for item in existing]
        sims = [DuplicateDetector.similarity(new_code, c) for c in codes]
        idx = int(np.argmax(sims))
        return sims[idx] >= threshold, sims[idx], idx

    @staticmethod
    def is_duplicate_with_gap(new_code: str, new_gap: float, existing_list: List[Dict[str, Any]], 
                              threshold: float = 0.8, gap_tolerance: float = 0.01) -> Tuple[bool, float, int, bool]:
        """Check if code is truly duplicate considering both similarity and gap values.
        
        Returns:
            (is_duplicate, similarity, matched_index, has_similar_code)
            - is_duplicate: True only if code similar AND gap values match
            - similarity: similarity score to most similar code
            - matched_index: index of most similar code (-1 if none)
            - has_similar_code: True if code similarity exceeds threshold (but gap differs)
        """
        if not existing_list:
            return False, 0.0, -1, False
        
        # Extract codes and gaps from dict list
        codes = [item['code'] for item in existing_list]
        gaps = [item['gap_pct'] for item in existing_list]
        
        # Calculate similarities
        sims = [DuplicateDetector.similarity(new_code, c) for c in codes]
        idx = int(np.argmax(sims))
        max_sim = sims[idx]
        
        # Check if code is similar enough
        if max_sim < threshold:
            return False, max_sim, idx, False
        
        # Code is similar, now check if gap values match
        existing_gap = gaps[idx]
        gap_diff = abs(new_gap - existing_gap)
        
        # True duplicate: similar code AND gap values match
        is_true_duplicate = gap_diff <= gap_tolerance
        
        return is_true_duplicate, max_sim, idx, True


class ParetoSelector:
    @staticmethod
    def dominates(s1: Dict[str, Any], s2: Dict[str, Any], objectives: List[Tuple[str, str]]) -> bool:
        better = worse = 0
        for metric, direction in objectives:
            v1, v2 = s1.get(metric, 1e9), s2.get(metric, 1e9)
            if direction == "min":
                if v1 < v2:
                    better += 1
                elif v1 > v2:
                    worse += 1
            else:
                if v1 > v2:
                    better += 1
                elif v1 < v2:
                    worse += 1
        return better > 0 and worse == 0

    @staticmethod
    def find_pareto_front(solutions: List[Dict[str, Any]], objectives: List[Tuple[str, str]]) -> List[Dict[str, Any]]:
        front: List[Dict[str, Any]] = []
        for i, s in enumerate(solutions):
            dominated = any(
                ParetoSelector.dominates(solutions[j], s, objectives)
                for j in range(len(solutions))
                if j != i
            )
            if not dominated:
                front.append(s)
        return front

    @staticmethod
    def best_solution(front: List[Dict[str, Any]], primary: str = "gap_pct", secondary: str = "code_length") -> Dict[str, Any]:
        if not front:
            return {}
        return min(front, key=lambda s: 100 * s.get(primary, 1e9) + s.get(secondary, 0))


class GreedySolver:
    @staticmethod
    def execute(code: str, n_cities: int, dist_matrix: np.ndarray) -> Optional[List[int]]:
        ns = {"np": np}
        try:
            exec(code, ns)
        except Exception:
            return None

        fn = ns.get("select_next_node")
        if fn is None:
            return None

        tour = [0]
        unvisited = set(range(1, n_cities))
        for _ in range(n_cities - 1):
            uv = np.array(sorted(unvisited), dtype=np.int32)
            try:
                nxt = fn(tour[-1], uv, dist_matrix)
                # 安全转换：处理可能返回数组的情况
                if isinstance(nxt, np.ndarray):
                    if len(nxt) == 0:
                        return None
                    nxt = int(nxt.flat[0])  # 取第一个元素
                else:
                    nxt = int(nxt)
            except Exception:
                return None
            if nxt == -1 or nxt not in unvisited:
                return None
            tour.append(nxt)
            unvisited.remove(nxt)
        return tour if not unvisited else None


def two_opt(tour: List[int], dist_matrix: np.ndarray, max_iter: int = 500) -> List[int]:
    best = tour[:]
    n = len(best)
    improved = True
    it = 0
    while improved and it < max_iter:
        improved = False
        it += 1
        for a in range(n - 1):
            for b in range(a + 2, n):
                a1 = best[a]
                a2 = best[a + 1]
                b1 = best[b]
                b2 = best[(b + 1) % n]
                d_old = dist_matrix[a1, a2] + dist_matrix[b1, b2]
                d_new = dist_matrix[a1, b1] + dist_matrix[a2, b2]
                if d_new < d_old - 1e-10:
                    best[a + 1 : b + 1] = best[a + 1 : b + 1][::-1]
                    improved = True
    return best


# -----------------------------
# Local llama-cpp agent
# -----------------------------
ALGORITHM_SYSTEM = (
    "You are an optimization assistant for TSP. "
    "Return STRICT JSON only with keys: algorithm_overview, algorithm_steps."
)

ALGORITHM_PROMPT = (
    "Design a greedy node-selection rule for TSP construction. "
    "The rule MUST use only these variables (already available): "
    "current_node (int), unvisited_nodes (numpy int array), distance_matrix (NxN numpy array), np. "
    "Do NOT use undefined symbols like w1, w2, alpha, X, x_cur. "
    "If you need weight constants, write them as numbers, e.g. 0.7. "
    "Return strict JSON only: "
    "{\"algorithm_overview\":\"...\",\"algorithm_steps\":[\"step1\",\"step2\",\"step3\"]}. "
    "algorithm_overview should be concise high-level summary. "
    "algorithm_steps should be concrete executable steps for code generation."
)

ALGORITHM_PROMPT_SMALL_MODEL = (
    "Design a SIMPLE and stable greedy node-selection rule for TSP. "
    "For small model: keep logic short, robust, deterministic. "
    "Only allowed variables: current_node (int), unvisited_nodes (numpy int array), "
    "distance_matrix (NxN numpy array), np. "
    "Do NOT use undefined symbols. Do NOT output pseudocode beyond required JSON. "
    "Do NOT suggest running tests/benchmarks/simulations. "
    "Return strict JSON only: "
    "{\"algorithm_overview\":\"...\",\"algorithm_steps\":[\"step1\",\"step2\",\"step3\"]}."
)

CODE_SYSTEM_SMALL_MODEL = (
    "You are a Python/numpy coder for TSP node selection. CRITICAL RULES:\n"
    "1. Output ONLY valid Python code, no markdown, explanations or tests.\n"
    "2. Start with exactly: import numpy as np\n"
    "3. Implement EXACTLY ONE function: def select_next_node(current_node, unvisited_nodes, distance_matrix):\n"
    "4. The function MUST return a single integer (Python int or numpy.int), never an array or None.\n"
    "5. When unvisited_nodes is empty, ALWAYS return -1 (use: if len(unvisited_nodes) == 0: return -1)\n"
    "6. Use only: np.array(), np.sum(), np.argmin(), np.min(), indexing, and basic math.\n"
    "7. NEVER use 'if array_comparison' directly (e.g., never 'if distance_matrix[i] == x').\n"
    "8. ALWAYS convert comparison results to scalar: use .item() or int() when needed.\n"
    "9. Return 'return int(node_value)' at the end to ensure scalar integer.\n"
    "10. No main block, no testing, no loop over all unvisited nodes (use vectorized operations).\n"
)


def _parse_algorithm_payload(raw: str) -> Dict[str, Any]:
    text = (raw or "").strip()
    payload: Dict[str, Any] = {}
    try:
        payload = json.loads(text)
    except Exception:
        m = re.search(r"\{[\s\S]*\}", text)
        if m:
            try:
                payload = json.loads(m.group(0))
            except Exception:
                payload = {}

    overview = str(payload.get("algorithm_overview", "")).strip() or "未提供算法概述"
    steps = payload.get("algorithm_steps", [])
    if isinstance(steps, str):
        steps = [s.strip() for s in re.split(r"\n|;", steps) if s.strip()]
    if not isinstance(steps, list):
        steps = []
    steps = [str(s).strip() for s in steps if str(s).strip()]
    if not steps:
        fallback = text.replace("\r", " ").replace("\n", " ").strip()
        steps = [fallback] if fallback else ["未提供算法步骤"]

    return {
        "algorithm_overview": overview,
        "algorithm_steps": steps,
    }


def _make_code_prompt(algorithm_steps_text: str) -> str:
    return "\n".join(
        [
            "Implement according to the algorithm steps below, STRICTLY following all rules.",
            "",
            "ALGORITHM_STEPS:",
            algorithm_steps_text,
            "",
            "CRITICAL RULES FOR CODE GENERATION:",
            "1) Return ONLY code, no explanations or markdown.",
            "2) Start EXACTLY with: import numpy as np",
            "3) Define EXACTLY ONE function: def select_next_node(current_node, unvisited_nodes, distance_matrix):",
            "4) The function MUST return a Python int or numpy integer, NEVER return a numpy array.",
            "5) When len(unvisited_nodes) == 0, ALWAYS return -1 (add this as first check).",
            "6) Use only: current_node, unvisited_nodes, distance_matrix, np, and integer constants.",
            "7) NEVER write: 'if array:', 'if any_array == value:', or similar array comparisons.",
            "8) Use np.where(), np.argmin(), or integer indexing instead.",
            "9) Always explicitly convert to int: 'return int(best_node)' at the end.",
            "10) Do NOT include tests, main(), or any function calls outside the definition.",
        ]
    )


class LlamaCppAlgorithmAgent:
    """Single-load local GGUF agent using llama-cpp-python."""

    def __init__(
        self,
        model_path: Path,
        n_ctx: int = 4096,
        n_gpu_layers: int = 35,
        n_threads: Optional[int] = None,
        seed: int = 42,
        temperature: float = 0.2,
        top_p: float = 0.9,
        max_tokens: int = 768,
        verbose: bool = False,
    ):
        if Llama is None:
            raise RuntimeError(
                "llama_cpp 未安装。请先安装：pip install llama-cpp-python"
            )
        if not model_path.is_absolute():
            raise ValueError(f"模型路径必须是绝对路径: {model_path}")
        if not model_path.exists():
            raise FileNotFoundError(f"模型文件不存在: {model_path}")

        self.model_path = model_path
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens

        # 只加载一次模型，后续每轮复用
        self.llm = Llama(
            model_path=str(model_path),
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            n_threads=n_threads if n_threads is not None else max((os.cpu_count() or 4) - 1, 1),
            seed=seed,
            verbose=verbose,
        )

    def _call(self, messages: List[Dict[str, str]], stage: str, iteration: int) -> Tuple[str, Dict[str, Any]]:
        # 明确做“无状态调用”：每轮请求前尽力重置
        if hasattr(self.llm, "reset"):
            try:
                self.llm.reset()
            except Exception:
                pass
        # 清除序列0的全部缓存（从头到尾）
        try:
            self.llm._ctx.kv_cache_seq_rm(0, -1, -1)
        except Exception:
            pass
        response = self.llm.create_chat_completion(
            messages=messages,
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=self.max_tokens,
        )

        choices = response.get("choices", [])
        content = ""
        if choices:
            content = (choices[0].get("message", {}) or {}).get("content", "") or ""

        usage = response.get("usage", {}) or {}
        usage_record = {
            "stage": stage,
            "iteration": iteration,
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "total_tokens": usage.get("total_tokens"),
            "ts": datetime.now().isoformat(timespec="seconds"),
        }
        TOKEN_USAGE_RECORDS.append(usage_record)
        PROMPT_INTERACTIONS.append(
            {
                "stage": stage,
                "iteration": iteration,
                "messages": messages,
                "response": content,
                "usage": usage_record,
            }
        )
        return content, usage_record

    def generate_algorithm(self, iteration: int) -> Dict[str, Any]:
        messages = [
            {"role": "system", "content": ALGORITHM_SYSTEM},
            {
                "role": "user",
                #"content": f"{ALGORITHM_PROMPT_SMALL_MODEL} Generation #{iteration}.",
                "content": f"{ALGORITHM_PROMPT} Generation #{iteration}.",
            },
        ]
        raw, usage = self._call(messages, stage="algorithm_generation", iteration=iteration)
        parsed = _parse_algorithm_payload(raw)
        parsed["usage"] = usage
        parsed["raw_algorithm_response"] = raw
        return parsed

    def generate_code(self, algorithm_steps_text: str, iteration: int) -> Tuple[str, Dict[str, Any], str]:
        messages = [
            {"role": "system", "content": CODE_SYSTEM_SMALL_MODEL},
            {"role": "user", "content": _make_code_prompt(algorithm_steps_text)},
        ]
        raw, usage = self._call(messages, stage="code_generation", iteration=iteration)
        return self._extract_code(raw), usage, raw

    @staticmethod
    def _extract_code(response: str) -> str:
        text = response.strip()

        m = re.search(r"```python\s*([\s\S]*?)```", text)
        if m:
            code = m.group(1).strip()
            if "select_next_node" in code:
                return code

        m = re.search(r"```\s*([\s\S]*?)```", text)
        if m:
            code = m.group(1).strip()
            if code.lower().startswith("python"):
                code = code[6:].strip()
            if "select_next_node" in code:
                return code

        if "def select_next_node" in text:
            idx_import = text.find("import numpy")
            idx_def = text.find("def select_next_node")
            start = idx_import if idx_import != -1 else idx_def
            return text[start:].strip() if start != -1 else text

        return text


# -----------------------------
# Baselines and benchmark
# -----------------------------
def nearest_neighbor(start: int, n: int, dist_matrix: np.ndarray) -> List[int]:
    visited = [False] * n
    tour = [start]
    visited[start] = True
    for _ in range(n - 1):
        curr = tour[-1]
        best_d, best_j = float("inf"), -1
        for j in range(n):
            if not visited[j] and dist_matrix[curr, j] < best_d:
                best_d, best_j = dist_matrix[curr, j], j
        tour.append(best_j)
        visited[best_j] = True
    return tour


def farthest_insertion(n: int, dist_matrix: np.ndarray) -> List[int]:
    i, j = np.unravel_index(np.argmax(dist_matrix), dist_matrix.shape)
    tour = [int(i), int(j)]
    in_tour = {int(i), int(j)}
    remaining = set(range(n)) - in_tour

    while remaining:
        ta = np.array(list(tour))
        ra = np.array(list(remaining))
        farthest = ra[np.argmax(dist_matrix[ra][:, ta].min(axis=1))]

        best_cost, best_pos = float("inf"), 1
        for pos in range(len(tour)):
            a, b = tour[pos], tour[(pos + 1) % len(tour)]
            cost = dist_matrix[a, farthest] + dist_matrix[farthest, b] - dist_matrix[a, b]
            if cost < best_cost:
                best_cost, best_pos = cost, pos + 1

        tour.insert(best_pos, int(farthest))
        in_tour.add(int(farthest))
        remaining.discard(int(farthest))

    return tour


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
OPTIMAL_EIL51 = 426.0


def run_cmafs_local_llama(
    model_path: Path,
    max_iterations: int = 5,
    n_ctx: int = 4096,
    n_gpu_layers: int = 35,
    n_threads: Optional[int] = None,
    seed: int = 42,
    temperature: float = 0.2,
    top_p: float = 0.9,
    max_tokens: int = 768,
    verbose: bool = True,
) -> Dict[str, Any]:
    coords, n_cities = TSPLoader.load_tsp_from_text(EIL51_TEXT)
    dist_matrix = DistanceCalculator.euclidean_distance_matrix(coords)

    agent = LlamaCppAlgorithmAgent(
        model_path=model_path,
        n_ctx=n_ctx,
        n_gpu_layers=n_gpu_layers,
        n_threads=n_threads,
        seed=seed,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        verbose=False,
    )

    nn_tour = nearest_neighbor(0, n_cities, dist_matrix)
    fi_tour = farthest_insertion(n_cities, dist_matrix)
    nn_eval = SolutionEvaluator.evaluate(nn_tour, dist_matrix, OPTIMAL_EIL51)
    fi_eval = SolutionEvaluator.evaluate(fi_tour, dist_matrix, OPTIMAL_EIL51)

    solutions_history: List[Dict[str, Any]] = []
    codes_history: List[Dict[str, Any]] = []  # Changed to store {code, gap_pct}
    duplicate_codes_history: List[Dict[str, Any]] = []  # Store duplicate codes with same gap value
    rejected_algorithms: List[str] = []
    objectives = [("gap_pct", "min"), ("code_length", "min")]

    n_ok = n_dup = n_fail = 0
    t0 = time.time()
    per_iteration_token_total: List[Dict[str, Any]] = []
    per_iteration_time_total: List[Dict[str, Any]] = []

    for it in range(1, max_iterations + 1):
        iteration_start = time.perf_counter()
        if verbose:
            print(f"\n--- Iteration {it}/{max_iterations} ---")

        iteration_token_sum = 0

        # Step1: 算法生成（独立，不参考前次历史）
        algo_payload = agent.generate_algorithm(it)
        algorithm_overview = algo_payload.get("algorithm_overview", "")
        algorithm_steps = algo_payload.get("algorithm_steps", [])
        raw_algorithm_response = algo_payload.get("raw_algorithm_response", "")
        if isinstance(algo_payload.get("usage", {}).get("total_tokens"), int):
            iteration_token_sum += int(algo_payload["usage"]["total_tokens"])

        algorithm_for_codegen = "\n".join(
            f"{idx + 1}. {step}" for idx, step in enumerate(algorithm_steps)
        )

        # Step2: 代码生成（独立，无上下文历史）
        code, code_usage, code_generation_raw = agent.generate_code(algorithm_for_codegen, it)
        if isinstance(code_usage.get("total_tokens"), int):
            iteration_token_sum += int(code_usage["total_tokens"])

        # Validation
        val = CodeValidator.validate_all(code)
        if not val["is_valid"]:
            if verbose:
                print(f"  [Validation FAIL] {val['errors']}")
            continue
        n_ok += 1

        # Step 3: Check for similar code but continue to execution
        has_similar_code = False
        similar_idx = -1
        sim_score = 0.0
        
        if codes_history:
            # Check code similarity
            codes_str_list = [item['code'] for item in codes_history]
            sims = [DuplicateDetector.similarity(code, c) for c in codes_str_list]
            similar_idx = int(np.argmax(sims))
            sim_score = sims[similar_idx]
            has_similar_code = sim_score >= 0.8  # DUPLICATE_THRESHOLD
            
            if has_similar_code and verbose:
                print(f"  [Similar Code Found] sim={sim_score:.2%} (will execute and compare gap)")

        # Step 4: Execute & evaluate
        t_iter = time.time()
        tour = GreedySolver.execute(code, n_cities, dist_matrix)
        if tour is None:
            n_fail += 1
            if verbose:
                print("  [Execution FAIL]")
            rejected_algorithms.append(algorithm_for_codegen)
            per_iteration_time_total.append(
                {
                    "iteration": it,
                    "status": "execution_fail",
                    "iteration_total_time_s": round(time.perf_counter() - iteration_start, 6),
                }
            )
            continue

        tour_improved = two_opt(tour, dist_matrix)
        metrics = SolutionEvaluator.evaluate(tour_improved, dist_matrix, OPTIMAL_EIL51)
        metrics_raw = SolutionEvaluator.evaluate(tour, dist_matrix, OPTIMAL_EIL51)
        gap_pct = metrics["gap_pct"]

        # Step 5: Now check if it's truly duplicate based on gap value
        if has_similar_code:
            existing_gap = codes_history[similar_idx]['gap_pct']
            gap_diff = abs(gap_pct - existing_gap)
            gap_tolerance = 0.01  # Allow 0.01% difference
            
            if gap_diff <= gap_tolerance:
                # True duplicate: similar code AND same gap result
                n_dup += 1
                if verbose:
                    print(f"  [TRUE DUPLICATE] sim={sim_score:.2%}, gap_diff={gap_diff:.4f}%, existing_gap={existing_gap:.2f}%")
                # Save duplicate code separately but don't process further
                duplicate_codes_history.append({
                    'iteration': it,
                    'algorithm_overview': algorithm_overview,
                    'algorithm_steps': algorithm_steps,
                    'algorithm_steps_for_codegen': algorithm_for_codegen,
                    'code': code,
                    'code_length': len(code),
                    'similarity': sim_score,
                    'gap_pct': gap_pct,
                    'existing_gap': existing_gap,
                    'is_valid': True,
                })
                per_iteration_time_total.append({
                    "iteration": it,
                    "status": "duplicate_reject",
                    "iteration_total_time_s": round(time.perf_counter() - iteration_start, 6),
                })
                # Skip to next iteration
                continue
            else:
                # Different gap: not a duplicate, treat as new solution
                if verbose:
                    print(f"  [NOT DUPLICATE] sim={sim_score:.2%}, gap_diff={gap_diff:.4f}%, existing_gap={existing_gap:.2f}%, new_gap={gap_pct:.2f}%")
        
        # Store the code with its gap value
        codes_history.append({
            'code': code,
            'gap_pct': gap_pct,
        })

        sol = {
            "iteration": it,
            "algorithm_overview": algorithm_overview,
            "algorithm_steps": algorithm_steps,
            "algorithm_steps_for_codegen": algorithm_for_codegen,
            "raw_algorithm_response": raw_algorithm_response,
            "raw_code_response": code_generation_raw,
            "code": code,
            "code_length": len(code),
            "gap_pct": metrics["gap_pct"],
            "gap_pct_raw": metrics_raw["gap_pct"],
            "distance": metrics["total_distance"],
            "is_valid": metrics["is_valid"],
            "time_s": round(time.time() - t_iter, 2),
            "reproducibility": 1.0 if metrics["is_valid"] else 0.0,
            "code_conciseness": round(1.0 / max(len(code), 1), 8),
            "dup_reject_rate": round(n_dup / max(it, 1), 6),
            "execution_failure_rate": round(n_fail / max(it, 1), 6),
            "iteration_token_total": iteration_token_sum,
        }
        solutions_history.append(sol)
        per_iteration_token_total.append({"iteration": it, "total_tokens": iteration_token_sum})

        if verbose:
            print(
                f"  dist={sol['distance']:.1f}, gap={sol['gap_pct']:.2f}%, "
                f"code_len={sol['code_length']}"
            )

    pareto = ParetoSelector.find_pareto_front(solutions_history, objectives)
    best = ParetoSelector.best_solution(pareto)

    token_total_all = 0
    token_counted = False
    for rec in TOKEN_USAGE_RECORDS:
        tt = rec.get("total_tokens")
        if isinstance(tt, int):
            token_total_all += tt
            token_counted = True

    metrics = {
        "total_iterations": max_iterations,
        "valid_solutions": len(solutions_history),
        "n_gen_ok": n_ok,
        "n_duplicates": n_dup,
        "n_exec_fail": n_fail,
        "total_time_s": round(time.time() - t0, 1),
        "avg_gap_pct": float(np.mean([s["gap_pct"] for s in solutions_history])) if solutions_history else None,
        "dup_reject_rate": round(n_dup / max(max_iterations, 1), 6),
        "execution_failure_rate": round(n_fail / max(max_iterations, 1), 6),
        "algorithm_reproducibility_avg": float(np.mean([s["reproducibility"] for s in solutions_history])) if solutions_history else None,
        "code_conciseness_avg": float(np.mean([s["code_conciseness"] for s in solutions_history])) if solutions_history else None,
        "token_total_all_iterations": token_total_all if token_counted else None,
        "per_iteration_token_total": per_iteration_token_total,
        "per_iteration_time_total": per_iteration_time_total,
        "distance_to_optimal_pct_per_solution": [
            {"iteration": s["iteration"], "gap_pct": s["gap_pct"]} for s in solutions_history
        ],
    }

    return {
        "solutions_history": solutions_history,
        "duplicate_codes_history": duplicate_codes_history,  # Duplicate codes stored separately
        "pareto_front": pareto,
        "best_solution": best,
        "prompt_interactions": PROMPT_INTERACTIONS,
        "token_usage_records": TOKEN_USAGE_RECORDS,
        "baselines": {
            "nn": nn_eval,
            "fi": fi_eval,
        },
        "metrics": metrics,
    }


def parse_args(args: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CMA-FS local llama-cpp GGUF runner")
    parser.add_argument("--model-path", type=Path, required=True, help="本地GGUF模型绝对路径")
    parser.add_argument("--max-iterations", type=int, default=5)
    parser.add_argument("--n-ctx", type=int, default=4096)
    parser.add_argument("--n-gpu-layers", type=int, default=35, help="GPU层数，CPU-only可设0")
    parser.add_argument("--n-threads", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-tokens", type=int, default=768)
    parser.add_argument("--cpu-only", action="store_true", help="强制CPU模式（等价 n_gpu_layers=0）")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(args)


def main() -> None:
    import sys
    # 如果没有命令行参数，使用 EXAMPLE_CLI_ARGS
    if len(sys.argv) == 1:
        args_to_parse = EXAMPLE_CLI_ARGS.split()
    else:
        args_to_parse = None
    
    args = parse_args(args_to_parse)

    model_path = args.model_path.expanduser().resolve()
    if not model_path.is_absolute():
        raise ValueError(f"--model-path 必须是绝对路径: {model_path}")

    n_gpu_layers = 0 if args.cpu_only else args.n_gpu_layers

    results = run_cmafs_local_llama(
        model_path=model_path,
        max_iterations=args.max_iterations,
        n_ctx=args.n_ctx,
        n_gpu_layers=n_gpu_layers,
        n_threads=args.n_threads,
        seed=args.seed,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        verbose=not args.quiet,
    )

    store = ResultStore(script_name="cma_fs_local_llama", base_dir=Path(__file__).resolve().parent / "outputs")
    store.save_run_meta(
        {
            "note": "local gguf via llama-cpp; one-time load + stateless per-iteration calls",
            "model_path": str(model_path),
            "n_gpu_layers": n_gpu_layers,
            "max_iterations": args.max_iterations,
        }
    )

    m = results["metrics"]
    log_lines = [
        "CMA-FS local llama execution completed.",
        f"iterations={m['total_iterations']}",
        f"valid_solutions={m['valid_solutions']}",
        f"duplicates={m['n_duplicates']}",
        f"execution_failures={m['n_exec_fail']}",
    ]
    store.save_text("execution_logs", "execution_log", "\n".join(log_lines))

    store.save_json(
        "algorithms",
        "cms_fs_local_algorithm_overview_and_steps",
        {
            "script": "cma_fs_local_llama",
            "algorithms": [
                {
                    "iteration": s.get("iteration"),
                    "algorithm_overview": s.get("algorithm_overview", ""),
                    "algorithm_steps": s.get("algorithm_steps", []),
                }
                for s in results.get("solutions_history", [])
            ],
        },
    )

    store.save_json(
        "pure_code",
        "all_generated_codes",
        {
            "script": "cma_fs_local_llama",
            "codes": [
                {
                    "iteration": s.get("iteration"),
                    "operator": "CMS-FS-LOCAL-LLAMA",
                    "code": s.get("code", ""),
                }
                for s in results.get("solutions_history", [])
            ],
        },
    )

    # Save duplicate codes separately (not used in further processing)
    if results.get('duplicate_codes_history'):
        store.save_json(
            'pure_code',
            'duplicate_codes',
            {
                'script': 'cma_fs_local_llama',
                'duplicate_codes': results.get('duplicate_codes_history', []),
                'note': 'These codes are similar to previously accepted codes and are saved but not used in further processing',
            },
        )

    store.save_json("solver_data", "solver_data", results)

    store.save_json(
        "prompt_interactions",
        "prompt_and_response",
        {
            "script": "cma_fs_local_llama",
            "interactions": results.get("prompt_interactions", []),
            "token_usage": results.get("token_usage_records", []),
        },
    )

    store.save_json(
        "evaluations",
        "evaluation_metrics",
        {
            "distance_to_optimal_pct": m.get("distance_to_optimal_pct_per_solution", []),
            "token_usage_per_dialog": results.get("token_usage_records", []),
            "token_usage_per_iteration_total": m.get("per_iteration_token_total", []),
            "algorithm_reproducibility": m.get("algorithm_reproducibility_avg"),
            "code_conciseness": m.get("code_conciseness_avg"),
            "duplicate_reject_rate": m.get("dup_reject_rate"),
            "execution_failure_rate": m.get("execution_failure_rate"),
            "baselines": results.get("baselines", {}),
        },
    )

    history = results.get("solutions_history", [])
    baselines = results.get("baselines", {})
    nn_gap = (baselines.get("nn") or {}).get("gap_pct")
    fi_gap = (baselines.get("fi") or {}).get("gap_pct")

    store.save_json(
        "plot_data",
        "plot_ready_data",
        {
            "gaps_by_iteration": [
                {"iteration": s.get("iteration"), "gap_pct": s.get("gap_pct")} for s in history
            ],
            "code_length_vs_gap": [
                {
                    "iteration": s.get("iteration"),
                    "code_length": s.get("code_length"),
                    "gap_pct": s.get("gap_pct"),
                }
                for s in history
            ],
            "baselines": {
                "nn_gap_pct": nn_gap,
                "fi_gap_pct": fi_gap,
            },
        },
    )

    print(f"Outputs saved under: {store.run_root}")


if __name__ == "__main__":
    main()
