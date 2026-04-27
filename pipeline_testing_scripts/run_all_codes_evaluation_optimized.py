"""
批量运行所有生成的代码对 TSPLIB 测试集进行评估
输出 gap 百分比到 CSV
带有超时机制的优化版本
"""
import json
import csv
import re
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional

import math
import sys
import traceback
import signal
import threading

# 常数
TSPLIB_DIR = Path('./TSPLIB')
OUTPUTS_DIR = Path('./outputs')
OPTIMAL_SOLUTIONS_FILE = TSPLIB_DIR / 'TSP的已知最优解.txt'
OUTPUT_CSV = Path('./evaluation_results_with_2opt_3.csv')

# 配置
CODE_TIMEOUT_SECONDS = 30  # 单个代码的超时时间（秒）
SKIP_LARGE_PROBLEMS = False  # 跳过超过 500 个城市的问题
USE_2OPT = True  # 是否应用 2-opt 后处理
TWO_OPT_MAX_ITER = 500  # 2-opt 最大迭代次数


class TimeoutException(Exception):
    pass


def timeout_handler(signum, frame):
    raise TimeoutException("代码执行超时")


def parse_optimal_solutions() -> Dict[str, float]:
    """从最优解文件中解析最优值"""
    optimal = {}
    
    with open(OPTIMAL_SOLUTIONS_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if ':' in line and line and not line.startswith('-'):
                # 跳过标题和分隔线
                if 'Optimal' in line or 'symmetric' in line:
                    continue
                parts = line.split(':')
                if len(parts) == 2:
                    problem_name = parts[0].strip()
                    try:
                        value = float(parts[1].strip())
                        optimal[problem_name] = value
                    except ValueError:
                        pass
    
    return optimal


def parse_tsp_file(tsp_path: Path) -> List[Tuple[float, float]]:
    """解析 TSP 文件并提取坐标"""
    points = []
    in_coord_section = False
    
    with open(tsp_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            
            if line == 'NODE_COORD_SECTION':
                in_coord_section = True
                continue
            
            if line == 'EOF':
                break
            
            if in_coord_section and line:
                parts = line.split()
                if len(parts) >= 3:
                    try:
                        # 格式: id x y
                        x = float(parts[1])
                        y = float(parts[2])
                        points.append((x, y))
                    except ValueError:
                        pass
    
    return points


def calculate_tour_length(points: List[Tuple[float, float]], tour: List[int]) -> float:
    """计算旅游长度"""
    total = 0.0
    n = len(tour)
    for i in range(n):
        p1 = points[tour[i]]
        p2 = points[tour[(i + 1) % n]]
        dist = math.hypot(p1[0] - p2[0], p1[1] - p2[1])
        total += dist
    return total


def build_distance_matrix(points: List[Tuple[float, float]]) -> 'np.ndarray':
    """构建距离矩阵"""
    import numpy as np
    n = len(points)
    dist_matrix = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            d = math.hypot(points[i][0] - points[j][0], 
                          points[i][1] - points[j][1])
            dist_matrix[i][j] = d
            dist_matrix[j][i] = d
    return dist_matrix


def two_opt(tour: List[int], dist_matrix, max_iter: int = TWO_OPT_MAX_ITER) -> List[int]:
    """
    2-opt 局部搜索改进算法
    
    Args:
        tour: 初始旅游（城市索引列表）
        dist_matrix: 预计算的距离矩阵
        max_iter: 最大改进迭代次数
    
    Returns:
        改进后的旅游（城市索引列表）
    """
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
                    best[a + 1:b + 1] = best[a + 1:b + 1][::-1]
                    improved = True
    
    return best


def extract_iteration_number(name: str) -> Optional[int]:
    match = re.search(r'iteration_(\d+)', name)
    if not match:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


def load_json_file(json_path: Path) -> Optional[Any]:
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return None


def validate_tour(tour: Any, n: int) -> bool:
    if not isinstance(tour, list) or len(tour) != n:
        return False
    if not all(isinstance(city, int) for city in tour):
        return False
    if not all(0 <= city < n for city in tour):
        return False
    return len(set(tour)) == n


def extract_codes_from_payload(data: Any) -> List[Any]:
    if isinstance(data, dict):
        if isinstance(data.get('codes'), list):
            return data['codes']
        if isinstance(data.get('all_solutions_codes'), list):
            return data['all_solutions_codes']
        if isinstance(data.get('population_codes'), list):
            return data['population_codes']
        if isinstance(data.get('duplicate_codes'), list):
            return data['duplicate_codes']
    elif isinstance(data, list):
        return data
    return []


def normalize_code_signature(code: str) -> str:
    return '\n'.join(line.rstrip() for line in code.strip().splitlines())


def parse_gap_value(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def update_gap_map(gap_map: Dict[str, float], code: Optional[str], gap_value: Optional[float]) -> None:
    if not code or gap_value is None:
        return
    signature = normalize_code_signature(code)
    if signature not in gap_map or gap_value < gap_map[signature]:
        gap_map[signature] = gap_value


def collect_gap_map_from_solver_data(timestamp_dir: Path) -> Dict[str, float]:
    gap_map: Dict[str, float] = {}
    solver_data_dir = timestamp_dir / 'solver_data'
    if not solver_data_dir.exists():
        return gap_map

    for solver_data_file in sorted(solver_data_dir.glob('*.json')):
        data = load_json_file(solver_data_file)
        if not isinstance(data, dict):
            continue

        final_code = ((data.get('final_proposal') or {}).get('code'))
        metrics_gap = parse_gap_value((data.get('evaluation_metrics') or {}).get('distance_to_optimal_pct'))
        summary_gap = parse_gap_value((((data.get('final_execution') or {}).get('returned') or {}).get('summary') or {}).get('avg_gap_pct'))
        update_gap_map(gap_map, final_code, metrics_gap)
        update_gap_map(gap_map, final_code, summary_gap)

        best_solution = data.get('best_solution') or {}
        update_gap_map(gap_map, best_solution.get('code'), parse_gap_value(best_solution.get('gap_pct')))

        for solution in data.get('all_solutions', []):
            if not isinstance(solution, dict):
                continue
            update_gap_map(gap_map, solution.get('code'), parse_gap_value(solution.get('gap_pct')))

        for attempt in data.get('attempts', []):
            if not isinstance(attempt, dict):
                continue
            proposal = attempt.get('proposal') or {}
            attempt_gap = parse_gap_value((((attempt.get('execution') or {}).get('returned') or {}).get('summary') or {}).get('avg_gap_pct'))
            update_gap_map(gap_map, proposal.get('code'), attempt_gap)

    return gap_map


def extract_gap_from_code_entry(code_entry: Any) -> Optional[float]:
    if not isinstance(code_entry, dict):
        return None
    for key in ('gap_pct', 'distance_to_optimal_pct', 'gap', 'distance_to_optimal'):
        gap_value = parse_gap_value(code_entry.get(key))
        if gap_value is not None:
            return gap_value
    return None


def build_tour_with_select_function(points: List[Tuple[float, float]], 
                                    select_func, dist_matrix=None) -> Optional[List[int]]:

    """通用回退包装器：多起点 greedy tour 构造。"""
    import numpy as np
    try:
        n = len(points)
        if dist_matrix is None:
            dist_matrix = build_distance_matrix(points)
        best_tour = None
        best_length = float('inf')

        for start in range(min(n, 3)):
            unvisited = np.array([i for i in range(n) if i != start], dtype=np.int64)
            tour = [start]
            current = start

            while unvisited.size > 0:
                next_node = select_func(current, unvisited, dist_matrix)
                if next_node == -1 or next_node not in unvisited:
                    break
                tour.append(int(next_node))
                unvisited = unvisited[unvisited != next_node]
                current = int(next_node)

            if len(tour) == n and len(set(tour)) == n:
                length = calculate_tour_length(points, tour)
                if length < best_length:
                    best_length = length
                    best_tour = tour

        return best_tour
    except Exception:
        return None


def build_tour_cma_fs_style(select_func, n_cities: int, dist_matrix, allow_ndarray_result: bool = False) -> Optional[List[int]]:
    import numpy as np

    tour = [0]
    unvisited = set(range(1, n_cities))
    for _ in range(n_cities - 1):
        uv = np.array(sorted(unvisited), dtype=np.int32)
        try:
            nxt = select_func(tour[-1], uv, dist_matrix)
            if allow_ndarray_result and isinstance(nxt, np.ndarray):
                if len(nxt) == 0:
                    return None
                nxt = int(nxt.flat[0])
            else:
                nxt = int(nxt)
        except Exception:
            return None
        if nxt == -1 or nxt not in unvisited:
            return None
        tour.append(nxt)
        unvisited.remove(nxt)
    return tour if not unvisited else None


def build_tour_dual_llm_cycle_heuristic(select_func, n_cities: int, dist_matrix) -> Optional[List[int]]:
    import numpy as np

    tour = [0]
    unvisited = set(range(1, n_cities))
    for _ in range(n_cities - 1):
        uv = np.array(sorted(unvisited), dtype=np.int32)
        try:
            nxt = int(select_func(tour[-1], uv, dist_matrix))
        except Exception:
            return None
        if nxt == -1 or nxt not in unvisited:
            return None
        tour.append(nxt)
        unvisited.remove(nxt)
    return tour if not unvisited else None


def two_opt_meoh_style(tour: List[int], dist_matrix, max_iter: int = 300) -> List[int]:
    return two_opt(tour, dist_matrix, max_iter=max_iter)


def two_opt_dual_llm_cycle_heuristic_style(tour: List[int], dist_matrix, max_iter: int = 300) -> List[int]:
    best = tour[:]
    n = len(best)
    improved = True
    iteration = 0
    while improved and iteration < max_iter:
        improved = False
        iteration += 1
        for a in range(n - 1):
            for b in range(a + 2, n):
                if a == 0 and b == n - 1:
                    continue
                a1, a2 = best[a], best[a + 1]
                b1, b2 = best[b], best[(b + 1) % n]
                d_old = float(dist_matrix[a1, a2] + dist_matrix[b1, b2])
                d_new = float(dist_matrix[a1, b1] + dist_matrix[a2, b2])
                if d_new < d_old - 1e-10:
                    best[a + 1:b + 1] = best[a + 1:b + 1][::-1]
                    improved = True
    return best


def resolve_dual_llm_cycle_heuristic_use_2opt(source_path: Path) -> bool:
    data = None
    if source_path.parent.name == 'solver_data':
        data = load_json_file(source_path)
    if data is None:
        iteration = extract_iteration_number(source_path.name)
        run_root = source_path.parents[1]
        if iteration is not None:
            matches = sorted((run_root / 'solver_data').glob(f'iteration_{iteration:02d}_solver_data*.json'))
            if matches:
                data = load_json_file(matches[0])
    if isinstance(data, dict):
        evaluation_metrics = data.get('evaluation_metrics') or {}
        if 'use_2opt' in evaluation_metrics:
            return bool(evaluation_metrics.get('use_2opt'))
        summary = (((data.get('final_execution') or {}).get('returned') or {}).get('summary') or {})
        if 'used_2opt' in summary:
            return bool(summary.get('used_2opt'))
    return True


def execute_method_code(code: str, points: List[Tuple[float, float]], method_name: str,
                        source_path: Optional[Path], dist_matrix=None) -> Tuple[Optional[float], bool, str]:
    import numpy as np

    namespace = {'__builtins__': __builtins__, 'np': np, 'numpy': np}
    exec(code, namespace)

    n = len(points)
    _dist_matrix = dist_matrix if dist_matrix is not None else build_distance_matrix(points)

    if method_name == 'dual_llm_cycle':
        solve_func = namespace.get('solve_tsp')
        if not callable(solve_func):
            return None, False, 'dual_llm_cycle_full_solver'
        tour = solve_func(points)
        if validate_tour(tour, n):
            return calculate_tour_length(points, tour), False, 'dual_llm_cycle_full_solver'
        return None, False, 'dual_llm_cycle_full_solver'

    if method_name == 'dual_llm_cycle_heuristic':
        select_func = namespace.get('select_next_node')
        if not callable(select_func):
            return None, False, 'dual_llm_cycle_heuristic_runner'
        tour = build_tour_dual_llm_cycle_heuristic(select_func, n, _dist_matrix)
        if tour is None:
            return None, False, 'dual_llm_cycle_heuristic_runner'
        use_2opt = True if source_path is None else resolve_dual_llm_cycle_heuristic_use_2opt(source_path)
        used_2opt = False
        if use_2opt:
            improved_tour = two_opt_dual_llm_cycle_heuristic_style(tour, _dist_matrix, max_iter=300)
            improved_length = calculate_tour_length(points, improved_tour)
            initial_length = calculate_tour_length(points, tour)
            if improved_length < initial_length - 1e-6:
                tour = improved_tour
                used_2opt = True
        return calculate_tour_length(points, tour), used_2opt, 'dual_llm_cycle_heuristic_runner'

    if method_name == 'cma_fs':
        select_func = namespace.get('select_next_node')
        if not callable(select_func):
            return None, False, 'cma_fs_greedy_2opt'
        tour = build_tour_cma_fs_style(select_func, n, _dist_matrix, allow_ndarray_result=False)
        if tour is None:
            return None, False, 'cma_fs_greedy_2opt'
        improved_tour = two_opt(tour, _dist_matrix, TWO_OPT_MAX_ITER)
        improved_length = calculate_tour_length(points, improved_tour)
        initial_length = calculate_tour_length(points, tour)
        used_2opt = improved_length < initial_length - 1e-6
        if used_2opt:
            tour = improved_tour
        return calculate_tour_length(points, tour), used_2opt, 'cma_fs_greedy_2opt'

    if method_name == 'cma_fs_local_llama':
        select_func = namespace.get('select_next_node')
        if not callable(select_func):
            return None, False, 'cma_fs_local_llama_greedy_2opt'
        tour = build_tour_cma_fs_style(select_func, n, _dist_matrix, allow_ndarray_result=True)
        if tour is None:
            return None, False, 'cma_fs_local_llama_greedy_2opt'
        improved_tour = two_opt(tour, _dist_matrix, TWO_OPT_MAX_ITER)
        improved_length = calculate_tour_length(points, improved_tour)
        initial_length = calculate_tour_length(points, tour)
        used_2opt = improved_length < initial_length - 1e-6
        if used_2opt:
            tour = improved_tour
        return calculate_tour_length(points, tour), used_2opt, 'cma_fs_local_llama_greedy_2opt'

    if method_name == 'meoh':
        select_func = namespace.get('select_next_node')
        if not callable(select_func):
            return None, False, 'meoh_greedy_2opt'
        tour = build_tour_cma_fs_style(select_func, n, _dist_matrix, allow_ndarray_result=False)
        if tour is None:
            return None, False, 'meoh_greedy_2opt'
        improved_tour = two_opt_meoh_style(tour, _dist_matrix, max_iter=300)
        improved_length = calculate_tour_length(points, improved_tour)
        initial_length = calculate_tour_length(points, tour)
        used_2opt = improved_length < initial_length - 1e-6
        if used_2opt:
            tour = improved_tour
        return calculate_tour_length(points, tour), used_2opt, 'meoh_greedy_2opt'

    if 'solve_tsp' in namespace:
        solve_func = namespace['solve_tsp']
        tour = solve_func(points)
        if validate_tour(tour, n):
            return calculate_tour_length(points, tour), False, 'fallback_full_solver'
        return None, False, 'fallback_full_solver'

    if 'select_next_node' in namespace:
        select_func = namespace['select_next_node']
        tour = build_tour_with_select_function(points, select_func, _dist_matrix)
        if tour is None:
            return None, False, 'fallback_select_wrapper'
        return calculate_tour_length(points, tour), False, 'fallback_select_wrapper'

    return None, False, 'unknown'


def try_execute_code_with_timeout(code: str, points: List[Tuple[float, float]], 
                                   problem_name: str, method_name: str,
                                   source_path: Optional[Path] = None, dist_matrix=None,
                                   timeout: int = CODE_TIMEOUT_SECONDS) -> Tuple[Optional[float], bool, str]:
    """按方法使用真实 runner 重放代码（带超时）。"""

    def execute():
        try:
            return execute_method_code(code, points, method_name, source_path, dist_matrix)
        except Exception:
            return None, False, 'unknown'

    result = [None, False, 'unknown']

    def target():
        try:
            result[0], result[1], result[2] = execute()
        except Exception:
            result[0], result[1], result[2] = None, False, 'unknown'

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(timeout=timeout)

    if thread.is_alive():
        return None, False, 'timeout'

    return result[0], result[1], result[2]





def find_best_code_from_solver_data(method_name: str, timestamp_dir: Path) -> Optional[Tuple[str, Path, float]]:
    solver_data_dir = timestamp_dir / 'solver_data'
    if not solver_data_dir.exists():
        return None

    if method_name in {'dual_llm_cycle', 'dual_llm_cycle_heuristic'}:
        best_candidate = None
        for solver_data_file in sorted(solver_data_dir.glob('iteration_*_solver_data*.json')):
            data = load_json_file(solver_data_file)
            if not isinstance(data, dict) or data.get('status') != 'success':
                continue
            gap = (data.get('evaluation_metrics') or {}).get('distance_to_optimal_pct')
            code = ((data.get('final_proposal') or {}).get('code'))
            if not code or gap is None:
                continue
            try:
                gap_value = float(gap)
            except (TypeError, ValueError):
                continue
            if best_candidate is None or gap_value < best_candidate[2]:
                best_candidate = (code, solver_data_file, gap_value)
        return best_candidate

    solver_data_files = sorted(solver_data_dir.glob('solver_data*.json'))
    if not solver_data_files:
        return None

    data = load_json_file(solver_data_files[0])
    if not isinstance(data, dict):
        return None

    if method_name in {'cma_fs', 'cma_fs_local_llama'}:
        best_solution = data.get('best_solution') or {}
        code = best_solution.get('code')
        gap = best_solution.get('gap_pct')
        if code and gap is not None:
            try:
                return code, solver_data_files[0], float(gap)
            except (TypeError, ValueError):
                return None

    if method_name == 'meoh':
        best_candidate = None
        for solution in data.get('all_solutions', []):
            if not isinstance(solution, dict):
                continue
            code = solution.get('code')
            gap = solution.get('gap_pct')
            if not code or gap is None:
                continue
            try:
                gap_value = float(gap)
            except (TypeError, ValueError):
                continue
            if best_candidate is None or gap_value < best_candidate[2]:
                best_candidate = (code, solver_data_files[0], gap_value)
        return best_candidate

    return None


def find_best_code_per_method() -> Dict[str, Tuple[str, Path]]:
    """为每个方法找到最佳代码。

    优先依据 solver_data 中记录的真实最佳结果选 code；找不到再回退 pure_code。
    返回: {method_name: (code_content, source_path)}
    """
    best_codes: Dict[str, Tuple[str, Path, float]] = {}

    for method_dir in OUTPUTS_DIR.iterdir():
        if not method_dir.is_dir():
            continue

        method_name = method_dir.name

        for timestamp_dir in method_dir.iterdir():
            if not timestamp_dir.is_dir() or timestamp_dir.name.startswith('_'):
                continue

            best_from_solver = find_best_code_from_solver_data(method_name, timestamp_dir)
            if best_from_solver is not None:
                code_content, source_path, gap_value = best_from_solver
                if method_name not in best_codes or gap_value < best_codes[method_name][2]:
                    best_codes[method_name] = (code_content, source_path, gap_value)
                continue

            pure_code_dir = timestamp_dir / 'pure_code'
            if not pure_code_dir.exists():
                continue

            fallback_candidate = None
            for json_file in sorted(pure_code_dir.glob('*.json')):
                data = load_json_file(json_file)
                codes = extract_codes_from_payload(data)
                if not codes:
                    continue
                first_code = codes[0]
                if isinstance(first_code, dict):
                    code_content = first_code.get('code', '')
                else:
                    code_content = first_code
                if code_content:
                    fallback_candidate = (code_content, json_file, float('inf'))
                    break

            if fallback_candidate is not None and method_name not in best_codes:
                best_codes[method_name] = fallback_candidate

    return {method_name: (code_content, source_path) for method_name, (code_content, source_path, _) in best_codes.items()}





def describe_code_entry(method_name: str, json_file: Path, code_entry: Any, index: int) -> str:
    iteration_hint = extract_iteration_number(json_file.name)
    if isinstance(code_entry, dict):
        operator = code_entry.get('operator')
        iteration = code_entry.get('iteration', iteration_hint if iteration_hint is not None else index)
        attempt = code_entry.get('attempt', index + 1)
        if operator:
            return f"{operator}_iter{iteration}"
        if iteration_hint is not None:
            return f"iter{iteration_hint}_att{attempt}"
        return f"iter{iteration}_att{attempt}"

    if iteration_hint is not None:
        return f"iter{iteration_hint}_att{index + 1}"
    return f"code_{index}"


def collect_all_codes() -> Dict[str, List[Tuple[str, Path, int, str, float]]]:
    """收集所有生成的代码。

    返回: {method_name: [(code_content, source_path, code_id, description, best_gap), ...]}
    """
    all_codes: Dict[str, List[Tuple[str, Path, int, str, float]]] = {}

    for method_dir in OUTPUTS_DIR.iterdir():
        if not method_dir.is_dir():
            continue

        method_name = method_dir.name
        codes_list: List[Tuple[str, Path, int, str, float]] = []

        for timestamp_dir in method_dir.iterdir():
            if not timestamp_dir.is_dir() or timestamp_dir.name.startswith('_'):
                continue

            gap_map = collect_gap_map_from_solver_data(timestamp_dir)

            pure_code_dir = timestamp_dir / 'pure_code'
            if not pure_code_dir.exists():
                continue

            for json_file in sorted(pure_code_dir.glob('*all_generated*.json')):
                data = load_json_file(json_file)
                codes = extract_codes_from_payload(data)
                if not codes:
                    continue

                for idx, code_entry in enumerate(codes):
                    if isinstance(code_entry, dict):
                        code_content = code_entry.get('code', '')
                    else:
                        code_content = code_entry
                    if not code_content:
                        continue
                    desc = describe_code_entry(method_name, json_file, code_entry, idx)
                    signature = normalize_code_signature(code_content)
                    entry_gap = extract_gap_from_code_entry(code_entry)
                    best_gap = entry_gap if entry_gap is not None else gap_map.get(signature, float('inf'))
                    codes_list.append((code_content, json_file, idx, desc, best_gap))

        if codes_list:
            all_codes[method_name] = codes_list

    return all_codes






def main():
    print("=" * 80)
    print("TSP 代码评估脚本（优化版本，带超时机制）")
    print("=" * 80)
    
    # 1. 读取最优解
    print("\n[1] 读取最优解...")
    optimal_solutions = parse_optimal_solutions()
    print(f"   找到 {len(optimal_solutions)} 个问题的最优解")
    
    # 2. 读取 TSP 测试集
    print("\n[2] 读取 TSP 测试集...")
    tsp_files = {}
    for tsp_file in TSPLIB_DIR.glob('*.tsp'):
        problem_name = tsp_file.stem
        try:
            points = parse_tsp_file(tsp_file)
            if points:
                # 跳过大型问题（如果配置了）
                if SKIP_LARGE_PROBLEMS and len(points) > 500:
                    print(f"   {problem_name}: {len(points)} 个城市 (跳过，太大)")
                    continue
                
                tsp_files[problem_name] = points
                print(f"   {problem_name}: {len(points)} 个城市")
        except Exception as e:
            print(f"   读取 {problem_name} 失败: {e}")
    
    print(f"   总共读取 {len(tsp_files)} 个 TSP 问题")
    
    # 3. 收集代码
    print("\n[3] 收集生成的代码...")
    all_codes = collect_all_codes()
    for method_name, codes_list in all_codes.items():
        print(f"   {method_name}: {len(codes_list)} 个代码")
    
    best_codes = find_best_code_per_method()
    print(f"\n   找到 {len(best_codes)} 个方法的最佳代码")
    
    # 4. 评估代码
    print("\n[4] 评估代码...")
    results = []
    
    total_tests = 0
    successful_tests = 0
    
    # 评估最佳代码
    print("\n   === 评估最佳代码 ===")
    evaluated_code_signatures: Dict[str, set] = {}
    for method_name, (code_content, json_path) in best_codes.items():
        print(f"\n   {method_name} (最佳):")
        evaluated_code_signatures.setdefault(method_name, set()).add(normalize_code_signature(code_content))

        # 预计算距离矩阵并在一个问题的所有代码间共享
        problem_dist_matrices = {}
        for problem_name in sorted(tsp_files.keys()):
            if problem_name in optimal_solutions:
                problem_dist_matrices[problem_name] = build_distance_matrix(tsp_files[problem_name])

        for problem_name, points in sorted(tsp_files.items()):
            if problem_name not in optimal_solutions:
                continue

            optimal_value = optimal_solutions[problem_name]
            dist_matrix = problem_dist_matrices.get(problem_name)
            solution_length, used_2opt, replay_method = try_execute_code_with_timeout(
                code_content, points, problem_name, method_name, json_path, dist_matrix
            )

            total_tests += 1

            if solution_length is not None:
                successful_tests += 1
                gap = ((solution_length - optimal_value) / optimal_value) * 100

                results.append({
                    'method': f"{method_name}_best",
                    'code_type': 'best',
                    'replay_method': replay_method,
                    'problem': problem_name,
                    'cities': len(points),
                    'optimal': optimal_value,
                    'solution': solution_length,
                    'gap_percent': gap,
                    'used_2opt': 'yes' if used_2opt else 'no',
                    'status': 'success'
                })

                opt_str = " (+2opt)" if used_2opt else ""
                print(f"     {problem_name}: solution={solution_length:.1f}, "
                      f"optimal={optimal_value:.1f}, gap={gap:.2f}%{opt_str}")
            else:
                results.append({
                    'method': f"{method_name}_best",
                    'code_type': 'best',
                    'replay_method': replay_method,
                    'problem': problem_name,
                    'cities': len(points),
                    'optimal': optimal_value,
                    'solution': None,
                    'gap_percent': None,
                    'used_2opt': 'no',
                    'status': 'timeout/failed'
                })

                print(f"     {problem_name}: 超时或失败")

    # 评估所有代码（采样：按最佳 gap 从小到大顺序采样，每个方法最多 3 个）
    print("\n   === 评估所有代码（按最佳gap顺序采样前3个） ===")
    for method_name, codes_list in all_codes.items():
        print(f"\n   {method_name} (所有代码):")

        # 预计算距离矩阵
        problem_dist_matrices = {}
        for problem_name in sorted(tsp_files.keys()):
            if problem_name in optimal_solutions:
                problem_dist_matrices[problem_name] = build_distance_matrix(tsp_files[problem_name])

        ordered_codes = sorted(codes_list, key=lambda item: (item[4], item[3], item[2]))
        selected_codes: List[Tuple[str, Path, int, str, float]] = []
        known_signatures = evaluated_code_signatures.setdefault(method_name, set())

        for code_content, json_path, code_id, desc, best_gap in ordered_codes:
            code_signature = normalize_code_signature(code_content)
            if code_signature in known_signatures:
                continue
            selected_codes.append((code_content, json_path, code_id, desc, best_gap))
            known_signatures.add(code_signature)
            if len(selected_codes) >= 3:
                break

        for code_idx, (code_content, json_path, code_id, desc, best_gap) in enumerate(selected_codes):
            method_desc = f"{method_name}_{desc}"

            for problem_name, points in sorted(tsp_files.items()):
                if problem_name not in optimal_solutions:
                    continue

                optimal_value = optimal_solutions[problem_name]
                dist_matrix = problem_dist_matrices.get(problem_name)
                solution_length, used_2opt, replay_method = try_execute_code_with_timeout(
                    code_content, points, problem_name, method_name, json_path, dist_matrix
                )

                total_tests += 1

                if solution_length is not None:
                    successful_tests += 1
                    gap = ((solution_length - optimal_value) / optimal_value) * 100

                    results.append({
                        'method': method_desc,
                        'code_type': 'all',
                        'replay_method': replay_method,
                        'problem': problem_name,
                        'cities': len(points),
                        'optimal': optimal_value,
                        'solution': solution_length,
                        'gap_percent': gap,
                        'used_2opt': 'yes' if used_2opt else 'no',
                        'status': 'success'
                    })

    # 5. 保存到 CSV

    print(f"\n[5] 保存结果到 CSV...")
    print(f"    总测试次数: {total_tests}, 成功: {successful_tests}, 成功率: {successful_tests/total_tests*100:.1f}%")
    
    if results:
        # 按 gap_percent 排序（成功的在前，失败的在后）
        results.sort(key=lambda x: (x['status'] != 'success', x['gap_percent'] if x['gap_percent'] is not None else float('inf')))
        
        # 写入 CSV
        with open(OUTPUT_CSV, 'w', newline='', encoding='utf-8-sig') as f:
            fieldnames = ['method', 'code_type', 'replay_method', 'problem', 'cities', 'optimal', 'solution', 'gap_percent', 'used_2opt', 'status']

            writer = csv.DictWriter(f, fieldnames=fieldnames)
            
            writer.writeheader()
            for row in results:
                writer.writerow(row)
        
        print(f"    结果已保存到: {OUTPUT_CSV}")
        print(f"    总共 {len(results)} 行结果")
        
        # 统计信息
        print("\n[6] 统计信息:")
        
        # 按方法统计
        method_stats = {}
        for result in results:
            method = result['method']
            if method not in method_stats:
                method_stats[method] = {'total': 0, 'success': 0, 'gaps': []}
            
            method_stats[method]['total'] += 1
            if result['status'] == 'success':
                method_stats[method]['success'] += 1
                method_stats[method]['gaps'].append(result['gap_percent'])
        
        print("\n   按方法统计:")
        for method, stats in sorted(method_stats.items()):
            success_rate = stats['success'] / stats['total'] * 100 if stats['total'] > 0 else 0
            avg_gap = sum(stats['gaps']) / len(stats['gaps']) if stats['gaps'] else 'N/A'
            print(f"   {method}: 成功率={success_rate:.1f}%, 平均gap={avg_gap if isinstance(avg_gap, str) else f'{avg_gap:.2f}%'}")
    
    print("\n" + "=" * 80)
    print("评估完成！")
    print("=" * 80)


if __name__ == '__main__':
    main()
