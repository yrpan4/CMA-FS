"""
批量测试 outputs 下 pure_code（含采纳与未采纳）代码在 eil51 问题上的可执行性。

复用 run_all_codes_evaluation_optimized 的执行逻辑（method-specific runner + timeout）。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent

# 复用原管道执行器（兼容直接运行/被外部 cwd 调用）
try:
    from run_all_codes_evaluation_optimized import (
        build_distance_matrix,
        extract_codes_from_payload,
        load_json_file,
        normalize_code_signature,
        parse_tsp_file,
        try_execute_code_with_timeout,
    )
except ModuleNotFoundError:
    optimized_path = BASE_DIR / "run_all_codes_evaluation_optimized.py"
    spec = importlib.util.spec_from_file_location("run_all_codes_evaluation_optimized", optimized_path)
    if spec is None or spec.loader is None:
        raise
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    build_distance_matrix = module.build_distance_matrix
    extract_codes_from_payload = module.extract_codes_from_payload
    load_json_file = module.load_json_file
    normalize_code_signature = module.normalize_code_signature
    parse_tsp_file = module.parse_tsp_file
    try_execute_code_with_timeout = module.try_execute_code_with_timeout


DEFAULT_OUTPUTS_DIR = BASE_DIR / "outputs"

DEFAULT_TSPLIB_DIR = BASE_DIR / "TSPLIB"
DEFAULT_OPTIMAL_FILE = DEFAULT_TSPLIB_DIR / "TSP的已知最优解.txt"
DEFAULT_PROBLEM = "eil51"
DEFAULT_TIMEOUT = 30
DEFAULT_OUTPUT_CSV = BASE_DIR / "pure_code_eil51_executability.csv"


def parse_optimal_solutions(optimal_file: Path) -> Dict[str, float]:
    """从最优解文本中读取 problem -> optimal 值。"""
    optimal: Dict[str, float] = {}
    if not optimal_file.exists():
        return optimal

    with optimal_file.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("-") or ":" not in line:
                continue
            if "Optimal" in line or "symmetric" in line:
                continue
            name, value = line.split(":", 1)
            try:
                optimal[name.strip()] = float(value.strip())
            except ValueError:
                continue
    return optimal


def iter_pure_code_files(outputs_dir: Path) -> Iterable[Tuple[str, Path, Path]]:
    """遍历 outputs/<method>/<timestamp>/pure_code/*.json。"""
    for method_dir in sorted(outputs_dir.iterdir()):
        if not method_dir.is_dir():
            continue
        method_name = method_dir.name

        for ts_dir in sorted(method_dir.iterdir()):
            if not ts_dir.is_dir() or ts_dir.name.startswith("_"):
                continue
            pure_code_dir = ts_dir / "pure_code"
            if not pure_code_dir.exists():
                continue

            for json_file in sorted(pure_code_dir.glob("*.json")):
                yield method_name, ts_dir, json_file


def classify_json_kind(json_file: Path) -> str:
    name = json_file.name.lower()
    if "duplicate" in name:
        return "duplicate"
    if "all_generated" in name:
        return "all_generated"
    return "other"


def get_entry_meta(code_entry: Any, idx: int) -> Tuple[Optional[int], Optional[int], Optional[str]]:
    """尽量提取 entry 内常见元信息（iteration/attempt/operator）。"""
    if not isinstance(code_entry, dict):
        return None, None, None

    iteration = code_entry.get("iteration")
    attempt = code_entry.get("attempt")
    operator = code_entry.get("operator")

    try:
        iteration = int(iteration) if iteration is not None else None
    except Exception:
        iteration = None

    try:
        attempt = int(attempt) if attempt is not None else None
    except Exception:
        attempt = None

    if operator is not None:
        operator = str(operator)

    return iteration, attempt, operator


def _safe_relpath(path: Path, base: Path) -> str:
    try:
        return str(path.resolve().relative_to(base.resolve()))
    except Exception:
        return str(path)


def collect_pure_codes(outputs_dir: Path, deduplicate: bool) -> List[Dict[str, Any]]:
    """收集 pure_code 中所有代码条目。"""
    rows: List[Dict[str, Any]] = []
    seen_signatures: set[str] = set()

    for method_name, ts_dir, json_file in iter_pure_code_files(outputs_dir):

        payload = load_json_file(json_file)
        if payload is None:
            continue

        codes = extract_codes_from_payload(payload)
        if not codes:
            continue

        json_kind = classify_json_kind(json_file)

        for idx, code_entry in enumerate(codes):
            if isinstance(code_entry, dict):
                code_content = code_entry.get("code", "")
            else:
                code_content = code_entry

            if not isinstance(code_content, str) or not code_content.strip():
                continue

            signature = normalize_code_signature(code_content)
            if deduplicate and signature in seen_signatures:
                continue
            if deduplicate:
                seen_signatures.add(signature)

            sig_hash = hashlib.sha1(signature.encode("utf-8")).hexdigest()[:12]
            iteration, attempt, operator = get_entry_meta(code_entry, idx)

            rows.append(
                {
                    "method": method_name,
                    "run_timestamp": ts_dir.name,
                    "json_file": _safe_relpath(json_file, outputs_dir),

                    "json_kind": json_kind,
                    "code_index": idx,
                    "entry_iteration": iteration,
                    "entry_attempt": attempt,
                    "entry_operator": operator,
                    "code_signature_hash": sig_hash,
                    "code": code_content,
                    "source_path": json_file,
                }
            )

    return rows


def evaluate_on_problem(
    rows: List[Dict[str, Any]],
    points: List[Tuple[float, float]],
    problem_name: str,
    optimal_value: Optional[float],
    timeout: int,
) -> List[Dict[str, Any]]:
    """逐条代码执行并产出结果。"""
    dist_matrix = build_distance_matrix(points)
    results: List[Dict[str, Any]] = []

    total = len(rows)
    success = 0

    for i, item in enumerate(rows, start=1):
        method_name = item["method"]
        source_path = item["source_path"]

        solution_length, used_2opt, replay_method = try_execute_code_with_timeout(
            code=item["code"],
            points=points,
            problem_name=problem_name,
            method_name=method_name,
            source_path=source_path,
            dist_matrix=dist_matrix,
            timeout=timeout,
        )

        if solution_length is not None:
            success += 1

        if solution_length is not None:
            status = "success"
        elif replay_method == "timeout":
            status = "timeout"
        else:
            status = "failed"

        gap_percent = None
        if solution_length is not None and optimal_value is not None and optimal_value > 0:
            gap_percent = (solution_length - optimal_value) / optimal_value * 100.0

        results.append(
            {
                "method": method_name,
                "run_timestamp": item["run_timestamp"],
                "json_file": item["json_file"],
                "json_kind": item["json_kind"],
                "code_index": item["code_index"],
                "entry_iteration": item["entry_iteration"],
                "entry_attempt": item["entry_attempt"],
                "entry_operator": item["entry_operator"],
                "code_signature_hash": item["code_signature_hash"],
                "problem": problem_name,
                "optimal": optimal_value,
                "solution": solution_length,
                "gap_percent": gap_percent,
                "used_2opt": "yes" if used_2opt else "no",
                "replay_method": replay_method,
                "status": status,
            }
        )

        if i % 20 == 0 or i == total:
            print(f"  进度: {i}/{total}, 当前成功 {success}/{i}")

    print(f"\n执行完成：成功 {success}/{total} ({(success / total * 100.0) if total else 0:.1f}%)")
    return results


def save_csv(results: List[Dict[str, Any]], output_csv: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "method",
        "run_timestamp",
        "json_file",
        "json_kind",
        "code_index",
        "entry_iteration",
        "entry_attempt",
        "entry_operator",
        "code_signature_hash",
        "problem",
        "optimal",
        "solution",
        "gap_percent",
        "used_2opt",
        "replay_method",
        "status",
    ]

    with output_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description="批量测试 pure_code 在单个 TSP 问题上的可执行性")
    parser.add_argument("--outputs-dir", type=Path, default=DEFAULT_OUTPUTS_DIR, help="outputs 根目录")
    parser.add_argument("--tsplib-dir", type=Path, default=DEFAULT_TSPLIB_DIR, help="TSPLIB 目录")
    parser.add_argument("--problem", type=str, default=DEFAULT_PROBLEM, help="要测试的 TSP 问题名（不带 .tsp）")
    parser.add_argument("--optimal-file", type=Path, default=DEFAULT_OPTIMAL_FILE, help="最优解文本文件路径")
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT, help="单条代码执行超时（秒）")
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV, help="输出 CSV 路径")
    parser.add_argument("--deduplicate", action="store_true", help="按代码签名去重后再执行")
    args = parser.parse_args()

    outputs_dir = args.outputs_dir.resolve()
    tsplib_dir = args.tsplib_dir.resolve()
    problem_name = args.problem.strip()

    if not outputs_dir.exists() or not outputs_dir.is_dir():
        raise FileNotFoundError(f"outputs 目录不存在或不可用: {outputs_dir}")
    if args.timeout <= 0:
        raise ValueError(f"timeout 必须为正整数，当前: {args.timeout}")

    tsp_file = tsplib_dir / f"{problem_name}.tsp"

    if not tsp_file.exists():
        raise FileNotFoundError(f"未找到问题文件: {tsp_file}")

    print("=" * 80)
    print("pure_code 批量可执行性测试（单问题）")
    print("=" * 80)
    print(f"问题: {problem_name}")
    print(f"输出目录: {outputs_dir}")
    print(f"超时: {args.timeout}s")
    print(f"去重: {'是' if args.deduplicate else '否（测试全部代码）'}")

    points = parse_tsp_file(tsp_file)
    if not points:
        raise RuntimeError(f"解析 TSP 文件失败或为空: {tsp_file}")

    optimal_map = parse_optimal_solutions(args.optimal_file)
    optimal_value = optimal_map.get(problem_name)
    if optimal_value is None:
        print(f"警告: 最优解文件中未找到 {problem_name}，将只输出可执行性，不计算 gap")

    print("\n[1] 收集 pure_code 代码...")
    rows = collect_pure_codes(outputs_dir, deduplicate=args.deduplicate)
    print(f"  收集到 {len(rows)} 条代码")

    if not rows:
        print("没有可测试代码，退出。")
        return

    print("\n[2] 执行代码测试...")
    results = evaluate_on_problem(
        rows=rows,
        points=points,
        problem_name=problem_name,
        optimal_value=optimal_value,
        timeout=args.timeout,
    )

    print("\n[3] 保存结果...")
    save_csv(results, args.output_csv)
    print(f"  结果已保存到: {args.output_csv}")


if __name__ == "__main__":
    main()
