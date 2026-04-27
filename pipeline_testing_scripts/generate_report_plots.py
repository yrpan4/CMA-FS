from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np


OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"
OPTIMAL_EIL51 = 426.0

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


def _safe_read_json(path: Path) -> Dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _collect_solver_records(outputs_root: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    if not outputs_root.exists():
        return records

    for script_dir in outputs_root.iterdir():
        if not script_dir.is_dir():
            continue
        for run_dir in script_dir.iterdir():
            solver_dir = run_dir / "solver_data"
            if not solver_dir.exists():
                continue
            for fp in solver_dir.glob("*.json"):
                data = _safe_read_json(fp)
                if not isinstance(data, dict):
                    continue
                records.append(
                    {
                        "script": script_dir.name,
                        "run": run_dir.name,
                        "file": str(fp),
                        "data": data,
                    }
                )
    return records


def _extract_gap_points(records: List[Dict[str, Any]]) -> List[Tuple[str, float]]:
    points: List[Tuple[str, float]] = []
    for rec in records:
        script = rec["script"]
        data = rec["data"]

        if "final_execution" in data:
            summary = ((data.get("final_execution") or {}).get("returned") or {}).get("summary") or {}
            gap = summary.get("avg_gap_pct")
            if isinstance(gap, (int, float)):
                points.append((script, float(gap)))

        if isinstance(data.get("solutions_history"), list):
            for item in data["solutions_history"]:
                if isinstance(item, dict) and isinstance(item.get("gap_pct"), (int, float)):
                    points.append((script, float(item["gap_pct"])))

        if isinstance(data.get("all_solutions"), list):
            for item in data["all_solutions"]:
                if isinstance(item, dict) and isinstance(item.get("gap_pct"), (int, float)):
                    points.append((script, float(item["gap_pct"])))
    return points


def _load_eil51_points() -> np.ndarray:
    coords: List[List[float]] = []
    in_section = False
    for raw in EIL51_TEXT.splitlines():
        line = raw.strip()
        if line.startswith("NODE_COORD_SECTION"):
            in_section = True
            continue
        if line.startswith("EOF"):
            break
        if in_section and line:
            parts = line.split()
            if len(parts) >= 3:
                coords.append([float(parts[1]), float(parts[2])])
    return np.array(coords, dtype=float)


def _build_distance_matrix(points: np.ndarray) -> np.ndarray:
    diff = points[:, np.newaxis, :] - points[np.newaxis, :, :]
    return np.sqrt((diff ** 2).sum(axis=-1))


def _tour_distance(tour: Sequence[int], dist_matrix: np.ndarray) -> float:
    if not tour:
        return float("inf")
    total = sum(float(dist_matrix[tour[i], tour[i + 1]]) for i in range(len(tour) - 1))
    return total + float(dist_matrix[tour[-1], tour[0]])


def _nearest_neighbor_tour(start: int, n: int, dist_matrix: np.ndarray) -> List[int]:
    visited = [False] * n
    tour = [start]
    visited[start] = True
    for _ in range(n - 1):
        cur = tour[-1]
        best_d = float("inf")
        best_j = -1
        for j in range(n):
            if not visited[j] and dist_matrix[cur, j] < best_d:
                best_d = float(dist_matrix[cur, j])
                best_j = j
        if best_j < 0:
            break
        tour.append(best_j)
        visited[best_j] = True
    return tour


def _farthest_insertion_tour(n: int, dist_matrix: np.ndarray) -> List[int]:
    i, j = np.unravel_index(np.argmax(dist_matrix), dist_matrix.shape)
    tour = [int(i), int(j)]
    in_tour = {int(i), int(j)}
    remaining = set(range(n)) - in_tour

    while remaining:
        ta = np.array(list(tour), dtype=int)
        ra = np.array(list(remaining), dtype=int)
        farthest = int(ra[np.argmax(dist_matrix[ra][:, ta].min(axis=1))])
        best_cost = float("inf")
        best_pos = 1
        for pos in range(len(tour)):
            a, b = tour[pos], tour[(pos + 1) % len(tour)]
            cost = float(dist_matrix[a, farthest] + dist_matrix[farthest, b] - dist_matrix[a, b])
            if cost < best_cost:
                best_cost = cost
                best_pos = pos + 1
        tour.insert(best_pos, farthest)
        in_tour.add(farthest)
        remaining.discard(farthest)

    return tour


def _two_opt(tour: List[int], dist_matrix: np.ndarray, max_iter: int = 500) -> List[int]:
    best = list(tour)
    n = len(best)
    improved = True
    it = 0
    while improved and it < max_iter:
        improved = False
        it += 1
        for a in range(n - 1):
            for b in range(a + 2, n):
                a1, a2 = best[a], best[a + 1]
                b1, b2 = best[b], best[(b + 1) % n]
                d_old = float(dist_matrix[a1, a2] + dist_matrix[b1, b2])
                d_new = float(dist_matrix[a1, b1] + dist_matrix[a2, b2])
                if d_new < d_old - 1e-10:
                    best[a + 1 : b + 1] = best[a + 1 : b + 1][::-1]
                    improved = True
    return best


def _execute_select_next_node_code(code: str, n_cities: int, dist_matrix: np.ndarray) -> Optional[List[int]]:
    ns: Dict[str, Any] = {"np": np}
    try:
        exec(code, ns)
    except Exception:
        return None
    fn = ns.get("select_next_node")
    if not callable(fn):
        return None

    tour = [0]
    unvisited = set(range(1, n_cities))
    for _ in range(n_cities - 1):
        uv = np.array(sorted(unvisited), dtype=np.int32)
        try:
            nxt = int(fn(tour[-1], uv, dist_matrix))
        except Exception:
            return None
        if nxt == -1 or nxt not in unvisited:
            return None
        tour.append(nxt)
        unvisited.remove(nxt)

    return tour if not unvisited else None


def _pareto_front_by_gap_and_len(points: List[Tuple[float, int]]) -> List[Tuple[float, int]]:
    # minimize gap, minimize code length
    front: List[Tuple[float, int]] = []
    for i, (g1, l1) in enumerate(points):
        dominated = False
        for j, (g2, l2) in enumerate(points):
            if i == j:
                continue
            if (g2 <= g1 and l2 <= l1) and (g2 < g1 or l2 < l1):
                dominated = True
                break
        if not dominated:
            front.append((g1, l1))
    return front


def _plot_tour(ax: Any, points: np.ndarray, tour: Sequence[int], title: str) -> None:
    ax.scatter(points[:, 0], points[:, 1], c="steelblue", s=30, zorder=3)
    if tour and len(tour) == len(points):
        seq = list(tour) + [tour[0]]
        xy = points[seq]
        ax.plot(xy[:, 0], xy[:, 1], c="tomato", linewidth=1.2, alpha=0.85)
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])


def _extract_script_series(script: str, data: Dict[str, Any], n: int, dist: np.ndarray) -> Dict[str, Any]:
    # 通用输出字段
    result: Dict[str, Any] = {
        "solutions": [],  # [{idx, gap, code_length, tour}]
        "best_gap": None,
        "best_tour": None,
        "pareto_points": [],  # [(gap, code_length)]
    }

    if script == "cma_fs":
        solutions = data.get("solutions_history") if isinstance(data.get("solutions_history"), list) else []
        for s in solutions:
            if not isinstance(s, dict):
                continue
            it = s.get("iteration")
            gp = s.get("gap_pct")
            cl = s.get("code_length")
            if isinstance(it, int) and isinstance(gp, (int, float)) and isinstance(cl, int):
                result["solutions"].append({"idx": it, "gap": float(gp), "code_length": cl, "tour": None})

        best = data.get("best_solution") if isinstance(data.get("best_solution"), dict) else {}
        best_code = str(best.get("code", "") or "")
        if best_code.strip():
            t = _execute_select_next_node_code(best_code, n, dist)
            if t:
                result["best_tour"] = _two_opt(t, dist)
        if isinstance(best.get("gap_pct"), (int, float)):
            result["best_gap"] = float(best["gap_pct"])
        elif result["solutions"]:
            result["best_gap"] = min(s["gap"] for s in result["solutions"])

        pareto = data.get("pareto_front") if isinstance(data.get("pareto_front"), list) else []
        for p in pareto:
            if isinstance(p, dict) and isinstance(p.get("gap_pct"), (int, float)) and isinstance(p.get("code_length"), int):
                result["pareto_points"].append((float(p["gap_pct"]), int(p["code_length"])))

    elif script == "meoh":
        all_solutions = data.get("all_solutions") if isinstance(data.get("all_solutions"), list) else []
        for s in all_solutions:
            if not isinstance(s, dict):
                continue
            idx = s.get("generation")
            gp = s.get("gap_pct")
            cl = s.get("code_length")
            tour = s.get("tour")
            if isinstance(idx, int) and isinstance(gp, (int, float)) and isinstance(cl, int):
                result["solutions"].append({"idx": idx, "gap": float(gp), "code_length": cl, "tour": tour if isinstance(tour, list) else None})

        if result["solutions"]:
            best_item = min(result["solutions"], key=lambda x: x["gap"])
            result["best_gap"] = float(best_item["gap"])
            if isinstance(best_item.get("tour"), list) and len(best_item["tour"]) == n:
                result["best_tour"] = best_item["tour"]

            pts = [(float(s["gap"]), int(s["code_length"])) for s in result["solutions"]]
            result["pareto_points"] = _pareto_front_by_gap_and_len(pts)

    elif script == "dual_llm_cycle":
        attempts = data.get("attempts") if isinstance(data.get("attempts"), list) else []
        for a in attempts:
            if not isinstance(a, dict):
                continue
            idx = a.get("attempt")
            exec_info = a.get("execution") if isinstance(a.get("execution"), dict) else {}
            returned = exec_info.get("returned") if isinstance(exec_info.get("returned"), dict) else {}
            cases = returned.get("cases") if isinstance(returned.get("cases"), list) else []
            case0 = cases[0] if cases and isinstance(cases[0], dict) else {}
            gp = case0.get("gap_pct")
            tour = case0.get("tour")
            proposal = a.get("proposal") if isinstance(a.get("proposal"), dict) else {}
            code = str(proposal.get("code", "") or "")
            cl = len(code) if code else None
            if isinstance(idx, int) and isinstance(gp, (int, float)) and isinstance(cl, int):
                result["solutions"].append({"idx": idx, "gap": float(gp), "code_length": cl, "tour": tour if isinstance(tour, list) else None})

        if not result["solutions"]:
            # fallback: final_execution
            fe = data.get("final_execution") if isinstance(data.get("final_execution"), dict) else {}
            ret = fe.get("returned") if isinstance(fe.get("returned"), dict) else {}
            cases = ret.get("cases") if isinstance(ret.get("cases"), list) else []
            case0 = cases[0] if cases and isinstance(cases[0], dict) else {}
            gp = case0.get("gap_pct")
            tour = case0.get("tour")
            prop = data.get("final_proposal") if isinstance(data.get("final_proposal"), dict) else {}
            code = str(prop.get("code", "") or "")
            if isinstance(gp, (int, float)):
                result["solutions"].append({"idx": 1, "gap": float(gp), "code_length": len(code), "tour": tour if isinstance(tour, list) else None})

        if result["solutions"]:
            best_item = min(result["solutions"], key=lambda x: x["gap"])
            result["best_gap"] = float(best_item["gap"])
            if isinstance(best_item.get("tour"), list) and len(best_item["tour"]) == n:
                result["best_tour"] = best_item["tour"]

            pts = [(float(s["gap"]), int(s["code_length"])) for s in result["solutions"]]
            result["pareto_points"] = _pareto_front_by_gap_and_len(pts)

    return result


def _generate_four_plots_for_script(script: str, record: Dict[str, Any], plot_root: Path, stamp: str) -> List[Path]:
    saved: List[Path] = []
    data = record.get("data") or {}
    run = str(record.get("run", "unknown"))

    points = _load_eil51_points()
    n = len(points)
    dist = _build_distance_matrix(points)

    nn_tour = _nearest_neighbor_tour(0, n, dist)
    fi_tour = _farthest_insertion_tour(n, dist)
    nn_gap = (_tour_distance(nn_tour, dist) - OPTIMAL_EIL51) / OPTIMAL_EIL51 * 100.0
    fi_gap = (_tour_distance(fi_tour, dist) - OPTIMAL_EIL51) / OPTIMAL_EIL51 * 100.0

    series = _extract_script_series(script, data, n, dist)
    best_gap = series.get("best_gap")
    best_tour = series.get("best_tour")
    sol = series.get("solutions") or []
    pareto_points = series.get("pareto_points") or []

    label = script.upper()

    # 1) Tour Comparison
    if isinstance(best_tour, list) and len(best_tour) == n:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
        _plot_tour(axes[0], points, nn_tour, f"Nearest Neighbor (gap={nn_gap:.2f}%)")
        _plot_tour(axes[1], points, fi_tour, f"Farthest Insertion (gap={fi_gap:.2f}%)")
        best_gap_text = f"{best_gap:.2f}%" if isinstance(best_gap, (int, float)) else "N/A"
        _plot_tour(axes[2], points, best_tour, f"{label} Best (gap={best_gap_text})")
        fig.suptitle(f"Tour Comparison - {label}", fontweight="bold")
        fig.tight_layout()
        p = plot_root / f"{script}_tour_comparison_{run}_{stamp}.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        saved.append(p)

    # 2) Heuristic Comparison
    vals = [nn_gap, fi_gap, float(best_gap) if isinstance(best_gap, (int, float)) else np.nan]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    bars = ax.bar(["Nearest Neighbor", "Farthest Insertion", f"{label} Best"], vals, color=["#6baed6", "#9ecae1", "#3182bd"])
    for bar, v in zip(bars, vals):
        txt = "N/A" if np.isnan(v) else f"{v:.2f}%"
        y = 0 if np.isnan(v) else v
        ax.text(bar.get_x() + bar.get_width() / 2, y, txt, ha="center", va="bottom")
    ax.set_ylabel("Gap to optimum (%)")
    ax.set_title(f"Heuristic Comparison - {label}", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p = plot_root / f"{script}_heuristic_comparison_{run}_{stamp}.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved.append(p)

    # 3) Solution Quality vs. Iteration/Attempt
    if sol:
        xs = np.array([int(x["idx"]) for x in sol], dtype=int)
        ys = np.array([float(x["gap"]) for x in sol], dtype=float)
        order = np.argsort(xs)
        xs = xs[order]
        ys = ys[order]
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(xs, ys, marker="o", linewidth=1.8)
        ax.set_xlabel("Iteration / Generation / Attempt")
        ax.set_ylabel("Gap to optimum (%)")
        ax.set_title(f"Solution Quality vs. Iteration - {label}", fontweight="bold")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        p = plot_root / f"{script}_quality_vs_iteration_{run}_{stamp}.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        saved.append(p)

    # 4) Pareto Front: Quality vs. Complexity
    if pareto_points:
        gaps = [float(g) for g, _ in pareto_points]
        lens = [int(l) for _, l in pareto_points]
        fig, ax = plt.subplots(figsize=(7.2, 5.0))
        ax.scatter(lens, gaps, s=60, alpha=0.85, edgecolors="black", linewidths=0.4)
        for i, (x, y) in enumerate(zip(lens, gaps), start=1):
            ax.annotate(str(i), (x, y), fontsize=8, xytext=(3, 3), textcoords="offset points")
        ax.set_xlabel("Code Complexity (code_length)")
        ax.set_ylabel("Solution Quality (gap %; lower is better)")
        ax.set_title(f"Pareto Front: Quality vs. Complexity - {label}", fontweight="bold")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        p = plot_root / f"{script}_pareto_quality_vs_complexity_{run}_{stamp}.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        saved.append(p)

    return saved


def generate_plots(outputs_root: Path, plot_root: Path) -> List[Path]:
    saved: List[Path] = []
    plot_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    records = _collect_solver_records(outputs_root)
    if not records:
        msg_path = plot_root / "no_data.txt"
        msg_path.write_text("No solver_data found under outputs directory.", encoding="utf-8")
        saved.append(msg_path)
        return saved

    # 全局：各脚本平均gap
    gaps = _extract_gap_points(records)
    if gaps:
        by_script: Dict[str, List[float]] = {}
        for script, v in gaps:
            by_script.setdefault(script, []).append(v)

        labels = list(by_script.keys())
        avg_vals = [sum(vs) / len(vs) for vs in by_script.values()]

        fig, ax = plt.subplots(figsize=(8, 4.5))
        bars = ax.bar(labels, avg_vals)
        for bar, val in zip(bars, avg_vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{val:.2f}%", ha="center", va="bottom")
        ax.set_title("Average Gap by Script")
        ax.set_ylabel("Gap to optimum (%)")
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()

        p = plot_root / f"avg_gap_by_script_{stamp}.png"
        fig.savefig(p, dpi=140)
        plt.close(fig)
        saved.append(p)

    # 各脚本：同款四图（如数据可用）
    latest_by_script: Dict[str, Dict[str, Any]] = {}
    for r in records:
        script = str(r.get("script", ""))
        if not script:
            continue
        cur = latest_by_script.get(script)
        if cur is None or str(r.get("run", "")) > str(cur.get("run", "")):
            latest_by_script[script] = r

    for script in ["cma_fs", "meoh", "dual_llm_cycle"]:
        rec = latest_by_script.get(script)
        if rec is None:
            continue
        saved.extend(_generate_four_plots_for_script(script, rec, plot_root, stamp))

    aggregate = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "records": len(records),
        "gap_points": [{"script": s, "gap_pct": g} for s, g in gaps],
        "generated_files": [str(p) for p in saved],
    }
    agg_path = plot_root / f"aggregate_{stamp}.json"
    agg_path.write_text(json.dumps(aggregate, ensure_ascii=False, indent=2), encoding="utf-8")
    saved.append(agg_path)

    return saved


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch generate plots from outputs/* saved JSON data")
    parser.add_argument("--outputs-root", type=Path, default=OUTPUTS_DIR)
    parser.add_argument(
        "--plot-root",
        type=Path,
        default=Path(__file__).resolve().parent / "report_plots" / datetime.now().strftime("%Y%m%d_%H%M%S"),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    saved = generate_plots(args.outputs_root.resolve(), args.plot_root.resolve())
    print("Generated files:")
    for p in saved:
        print(f"- {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
