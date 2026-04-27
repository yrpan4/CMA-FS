# -*- coding: utf-8 -*-
"""
MEOH-CMA/FS Integrated: Multi-objective Evolution of Heuristics with CMA/FS Structure

Combines:
1. MEOH流程：初始化(I1) + 多代进化(E1/E2/M1/M2) + 种群维护 + Pareto选择
2. CMA-FS结构：模块化设计、验证、2-opt优化、可视化
3. TSPLIB数据：eil51基准问题（51城市）

使用CMA-FS的API配置和测试数据
"""

import openai
import os, re, ast, json, time, difflib, traceback, warnings
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from typing import List, Dict, Tuple, Optional, Any, Callable
from datetime import datetime
from dataclasses import dataclass
from pathlib import Path

from result_store import ResultStore


warnings.filterwarnings('ignore')
np.random.seed(42)

# 全局记录容器（在任何采样流程前初始化）
PROMPT_INTERACTIONS: List[Dict[str, Any]] = []
TOKEN_USAGE_RECORDS: List[Dict[str, Any]] = []

print('=' * 70)

print('MEOH-CMA/FS Integrated: Evolution-based TSP Heuristic Generation')
print('=' * 70)

# ============================================================
# Section 1: Configuration (同CMA-FS)
# ============================================================

API_KEY = ""  # REDACTED: Set via environment variable or config file
HOST_URL = ""  # REDACTED: Set via environment variable or config file
MODEL = "gpt-5-nano"

# MEOH特定参数
MAX_GENERATIONS = 6          # 进化代数（演示：只需1代）
MAX_SAMPLE_NUMS = 150          # 总采样预算
POP_SIZE = 2                 # 种群大小（需要 >= SELECTION_NUM）
SELECTION_NUM = 2            # 交叉时选择的亲代数
USE_2OPT = True              # 是否应用2-opt局部优化


print(f'Model       : {MODEL}')
print(f'Host        : {HOST_URL}')
print(f'Max Generations : {MAX_GENERATIONS}')
print(f'Max Samples : {MAX_SAMPLE_NUMS}')
print(f'Population Size : {POP_SIZE}')
print()

# ============================================================
# Section 2: Core Classes (from CMA-FS)
# ============================================================

class TSPLoader:
    """Parse TSPLIB-format .tsp files."""
    @staticmethod
    def load_tsp_from_text(tsp_text: str):
        coords, in_section = [], False
        for line in tsp_text.splitlines():
            line = line.strip()
            if line.startswith('NODE_COORD_SECTION'):
                in_section = True; continue
            if line.startswith('EOF') or line.startswith('DEMAND_SECTION'):
                break
            if in_section and line:
                parts = line.split()
                if len(parts) >= 3:
                    coords.append([float(parts[1]), float(parts[2])])
        return np.array(coords), len(coords)


class DistanceCalculator:
    @staticmethod
    def euclidean_distance_matrix(coords: np.ndarray) -> np.ndarray:
        diff = coords[:, np.newaxis, :] - coords[np.newaxis, :, :]
        return np.sqrt((diff ** 2).sum(axis=-1))

    @staticmethod
    def tour_distance(tour: list, dist_matrix: np.ndarray) -> float:
        total = sum(dist_matrix[tour[i], tour[i+1]] for i in range(len(tour)-1))
        return float(total + dist_matrix[tour[-1], tour[0]])


class SolutionEvaluator:
    @staticmethod
    def evaluate(tour: list, dist_matrix: np.ndarray, best_known: float) -> dict:
        total = DistanceCalculator.tour_distance(tour, dist_matrix)
        gap = (total - best_known) / best_known * 100.0
        valid = len(set(tour)) == len(tour)
        return {
            'total_distance': round(total, 2),
            'best_known': best_known,
            'gap_pct': round(gap, 2),
            'is_valid': valid,
            'n_cities': len(tour)
        }


class CodeValidator:
    REQUIRED_FUNC = 'select_next_node'
    REQUIRED_ARGS = ['current_node', 'unvisited_nodes', 'distance_matrix']

    @classmethod
    def validate_syntax(cls, code: str):
        try:
            ast.parse(code)
            return True, ''
        except SyntaxError as e:
            return False, f'SyntaxError: {e}'

    @classmethod
    def validate_signature(cls, code: str):
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return False, 'Syntax error prevents signature check'
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == cls.REQUIRED_FUNC:
                args = [a.arg for a in node.args.args]
                missing = [a for a in cls.REQUIRED_ARGS if a not in args]
                if missing:
                    return False, f'Missing args: {missing}'
                return True, ''
        return False, f'Function `{cls.REQUIRED_FUNC}` not found'

    @classmethod
    def validate_no_free_vars(cls, code: str):
        ns = {'np': np}
        try:
            exec(code, ns)
        except Exception as e:
            return False, f'Exec error: {e}'
        if 'select_next_node' not in ns:
            return True, ''
        fn = ns['select_next_node']
        dummy_dist = np.array([[0,1,2],[1,0,1],[2,1,0]], dtype=float)
        try:
            result = fn(0, np.array([1, 2]), dummy_dist)
            if not isinstance(result, (int, np.integer)):
                return False, f'Function returned non-int: {type(result)}'
            result2 = fn(0, np.array([], dtype=np.int32), dummy_dist)
            if result2 != -1:
                return False, f'Empty unvisited should return -1, got {result2}'
        except Exception as e:
            return False, f'Runtime error on dummy input: {e}'
        return True, ''

    @classmethod
    def validate_all(cls, code: str) -> dict:
        errors = []
        ok1, msg1 = cls.validate_syntax(code)
        if not ok1: errors.append(msg1)
        ok2, msg2 = cls.validate_signature(code)
        if not ok2: errors.append(msg2)
        if ok1 and ok2:
            ok3, msg3 = cls.validate_no_free_vars(code)
            if not ok3: errors.append(msg3)
        return {'is_valid': len(errors) == 0, 'errors': errors}


class DuplicateDetector:
    @staticmethod
    def similarity(code_a: str, code_b: str) -> float:
        return difflib.SequenceMatcher(None, code_a, code_b).ratio()

    @staticmethod
    def is_duplicate(new_code: str, existing: list, threshold: float = 0.80):
        if not existing:
            return False, 0.0, -1
        sims = [DuplicateDetector.similarity(new_code, c) for c in existing]
        idx = int(np.argmax(sims))
        return sims[idx] >= threshold, sims[idx], idx


class ParetoSelector:
    @staticmethod
    def dominates(s1: dict, s2: dict, objectives: list) -> bool:
        better = worse = 0
        for metric, direction in objectives:
            v1, v2 = s1.get(metric, 1e9), s2.get(metric, 1e9)
            if direction == 'min':
                if v1 < v2: better += 1
                elif v1 > v2: worse += 1
            else:
                if v1 > v2: better += 1
                elif v1 < v2: worse += 1
        return better > 0 and worse == 0

    @staticmethod
    def find_pareto_front(solutions: list, objectives: list) -> list:
        if not solutions: return []
        front = []
        for i, s in enumerate(solutions):
            dominated = any(
                ParetoSelector.dominates(solutions[j], s, objectives)
                for j in range(len(solutions)) if j != i
            )
            if not dominated: front.append(s)
        return front

    @staticmethod
    def best_solution(front: list, primary='gap_pct', secondary='code_length') -> dict:
        if not front: return {}
        return min(front, key=lambda s: 100 * s.get(primary, 1e9) + s.get(secondary, 0))


class GreedySolver:
    @staticmethod
    def execute(code: str, n_cities: int, dist_matrix: np.ndarray):
        ns = {'np': np}
        try:
            exec(code, ns)
        except Exception as e:
            return None
        if 'select_next_node' not in ns:
            return None
        select_fn = ns['select_next_node']
        tour, unvisited = [0], set(range(1, n_cities))
        for _ in range(n_cities - 1):
            uv = np.array(sorted(unvisited), dtype=np.int32)
            try:
                nxt = int(select_fn(tour[-1], uv, dist_matrix))
            except Exception:
                return None
            if nxt == -1 or nxt not in unvisited:
                return None
            tour.append(nxt); unvisited.remove(nxt)
        return tour if not unvisited else None


def two_opt(tour: list, dist_matrix: np.ndarray, max_iter: int = 300) -> list:
    """2-opt local search (same as CMA-FS)."""
    best = tour[:]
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
                d_old = dist_matrix[a1, a2] + dist_matrix[b1, b2]
                d_new = dist_matrix[a1, b1] + dist_matrix[a2, b2]
                if d_new < d_old - 1e-10:
                    best[a + 1:b + 1] = best[a + 1:b + 1][::-1]
                    improved = True
    return best


# ============================================================
# Section 3: MEOH Prompts (Evolution Operators)
# ============================================================

class MEoHPrompts:
    """All prompts for MEOH operators."""
    
    TSP_TASK = (
        "Design a greedy node-selection rule for TSP construction. "
        "The rule MUST use only: current_node (int), unvisited_nodes (numpy int array), "
        "distance_matrix (NxN numpy array), np. "
        "Do NOT use undefined symbols. If you need weight constants, write them as numbers. "
        "Output ONLY executable Python code starting with 'import numpy as np'. "
        "Include the complete function 'def select_next_node(current_node, unvisited_nodes, distance_matrix)'. "
        "No markdown fences, no explanation."
    )

    @staticmethod
    def get_prompt_i1() -> str:
        """Initial population generation (I1)."""
        return (
            f"{MEoHPrompts.TSP_TASK} "
            "Generate a novel and creative algorithm."
        )

    @staticmethod
    def get_prompt_e1(parent_codes: List[str]) -> str:
        """Crossover - totally different (E1)."""
        # Only use first 500 chars of each parent to keep prompt short
        parents_str = "\n".join([f"Algorithm {i+1}:\n{c[:500]}" for i, c in enumerate(parent_codes)])
        return (
            f"{MEoHPrompts.TSP_TASK}\n\n"
            f"Based on these {len(parent_codes)} algorithms:\n{parents_str}\n\n"
            "Create a TOTALLY DIFFERENT algorithm."
        )

    @staticmethod
    def get_prompt_e2(parent_codes: List[str]) -> str:
        """Crossover - motivated variant (E2)."""
        parents_str = "\n".join([f"Algorithm {i+1}:\n{c[:500]}" for i, c in enumerate(parent_codes)])
        return (
            f"{MEoHPrompts.TSP_TASK}\n\n"
            f"Based on these {len(parent_codes)} algorithms:\n{parents_str}\n\n"
            "Create a DIFFERENT algorithm motivated by the common backbone idea."
        )

    @staticmethod
    def get_prompt_m1(parent_code: str) -> str:
        """Mutation - algorithm form (M1)."""
        return (
            f"{MEoHPrompts.TSP_TASK}\n\n"
            f"Based on this algorithm:\n{parent_code[:500]}\n\n"
            "Create a MODIFIED version with different form."
        )

    @staticmethod
    def get_prompt_m2(parent_code: str) -> str:
        """Mutation - parameters (M2)."""
        return (
            f"{MEoHPrompts.TSP_TASK}\n\n"
            f"Based on this algorithm:\n{parent_code[:500]}\n\n"
            "Create a version with DIFFERENT PARAMETERS/weights."
        )


# ============================================================
# Section 4: LLM Agent (using OpenAI SDK)
# ============================================================

class AlgorithmAgent:
    """Generate code using OpenAI API."""
    
    def __init__(self, api_key, model="gpt-5-nano", host_url=""):
        self.model = model
        self.client = openai.OpenAI(
            base_url=f"{host_url}/v1",
            api_key=api_key,
            timeout=120,
        )

    def _call(self, prompt: str, generation: int, operator: str) -> str:
        """Call LLM with prompt and record usage."""
        global PROMPT_INTERACTIONS, TOKEN_USAGE_RECORDS
        PROMPT_INTERACTIONS = globals().get('PROMPT_INTERACTIONS') if isinstance(globals().get('PROMPT_INTERACTIONS'), list) else []
        TOKEN_USAGE_RECORDS = globals().get('TOKEN_USAGE_RECORDS') if isinstance(globals().get('TOKEN_USAGE_RECORDS'), list) else []

        dialog_start = time.perf_counter()

        messages = [

            {
                "role": "system",
                "content": "You are a Python/TSP expert. Output ONLY complete, executable Python code. "
                "No markdown fences, no explanation. Start with: import numpy as np",
            },
            {"role": "user", "content": prompt},
        ]
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
        )
        dialog_elapsed_sec = time.perf_counter() - dialog_start

        data = response.model_dump()
        content = data["choices"][0]["message"]["content"] or ""
        usage = data.get("usage") or {}
        usage_record = {
            "generation": generation,
            "operator": operator,
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "total_tokens": usage.get("total_tokens"),
            "dialog_elapsed_sec": round(dialog_elapsed_sec, 6),
            "ts": datetime.now().isoformat(timespec="seconds"),
        }
        TOKEN_USAGE_RECORDS.append(usage_record)
        PROMPT_INTERACTIONS.append(
            {
                "generation": generation,
                "operator": operator,
                "messages": messages,
                "response": content,
                "usage": usage_record,
            }
        )
        return content

    def generate_code_from_prompt(self, prompt: str, generation: int, operator: str) -> str:
        """Generate code from a prompt."""
        raw = self._call(prompt, generation=generation, operator=operator)
        return self._extract_code(raw)



    @staticmethod
    def _extract_code(response: str) -> str:
        """Extract Python code from response with multiple fallback strategies."""
        text = response.strip()
        
        # Strategy 1: Look for python fenced block
        m = re.search(r'```python\s*([\s\S]*?)```', text)
        if m:
            code = m.group(1).strip()
            if "select_next_node" in code:
                return code
        
        # Strategy 2: Look for any fenced block
        m = re.search(r'```\s*([\s\S]*?)```', text)
        if m:
            code = m.group(1).strip()
            if code.lower().startswith("python"):
                code = code[6:].strip()
            if "select_next_node" in code:
                return code
        
        # Strategy 3: Find from "import numpy" to end
        if "import numpy" in text:
            idx = text.find("import numpy")
            potential_code = text[idx:].strip()
            if "select_next_node" in potential_code:
                return potential_code
        
        # Strategy 4: Find from "def select_next_node" to end
        if "def select_next_node" in text:
            idx = text.find("def select_next_node")
            # Look backwards for imports
            for kw in ["import numpy as np", "import numpy"]:
                if kw in text[:idx]:
                    idx2 = text.rfind(kw)
                    return text[idx2:].strip()
            return text[idx:].strip()
        
        # Strategy 5: If nothing worked, try to construct from response
        # This handles cases where LLM outputs code inline
        if "np.array" in text or "distance_matrix[" in text:
            # Likely contains code, prefix with import if missing
            if "import numpy" not in text:
                return "import numpy as np\n\n" + text
            return text
        
        # Strategy 6: Return as-is (last resort)
        return text


# ============================================================
# Section 5: MEOH Data Structures
# ============================================================

@dataclass
class Individual:
    """Individual in the population."""
    code: str
    gap_pct: float
    code_length: int
    generation: int
    operator: str  # I1, E1, E2, M1, M2
    tour: Optional[list] = None
    score: Tuple[float, float] = (float('inf'), float('inf'))  # (gap, length)

    def update_score(self):
        """Update multi-objective score."""
        self.score = (self.gap_pct, self.code_length)

    def __repr__(self):
        return f"Ind(gen={self.generation}, gap={self.gap_pct:.2f}%, op={self.operator})"


class Population:
    """Population with Pareto-based selection."""
    
    def __init__(self, max_size: int = 10):
        self.max_size = max_size
        self.individuals: List[Individual] = []

    def add(self, individual: Individual):
        """Add individual."""
        self.individuals.append(individual)

    def select_parents(self, num_parents: int = 2) -> List[Individual]:
        """Select best individuals as parents."""
        if len(self.individuals) < num_parents:
            return self.individuals[:]
        valid = [ind for ind in self.individuals if not np.isinf(ind.score[0])]
        if not valid:
            return self.individuals[:num_parents]
        valid.sort(key=lambda x: x.score[0])
        return valid[:num_parents]

    def update_population(self):
        """Update using non-dominated sorting."""
        if len(self.individuals) <= self.max_size:
            return
        
        def is_dominated(ind1, ind2):
            better = any(ind2.score[i] < ind1.score[i] for i in range(2))
            not_worse = all(ind2.score[i] <= ind1.score[i] for i in range(2))
            return better and not_worse

        front = []
        for ind in self.individuals:
            if not any(is_dominated(ind, other) for other in self.individuals if other != ind):
                front.append(ind)

        if len(front) < self.max_size:
            remaining = [ind for ind in self.individuals if ind not in front]
            remaining.sort(key=lambda x: x.score[0])
            front.extend(remaining[:self.max_size - len(front)])

        self.individuals = front[:self.max_size]

    def __len__(self):
        return len(self.individuals)


# ============================================================
# Section 6: MEOH Main Algorithm
# ============================================================

class MEoH:
    """Multi-objective Evolution of Heuristics."""
    
    def __init__(self, agent: AlgorithmAgent, dist_matrix: np.ndarray, 
                 n_cities: int, best_known: float, max_generations: int, 
                 max_sample_nums: int, pop_size: int, selection_num: int,
                 log_dir: Optional[str] = None):
        self.agent = agent
        self.dist_matrix = dist_matrix
        self.n_cities = n_cities
        self.best_known = best_known
        self.max_generations = max_generations
        self.max_sample_nums = max_sample_nums
        self.pop_size = pop_size
        self.selection_num = selection_num
        
        self.population = Population(max_size=pop_size)
        self.all_solutions: List[Individual] = []
        self.codes_history: List[str] = []
        self.duplicate_codes_history: List[Dict[str, Any]] = []  # Store duplicate codes separately
        
        self.sample_count = 0
        self.generation = 0
        self.iteration_time_records: List[Dict[str, Any]] = []

        runtime_log_dir = Path(log_dir) if log_dir else (Path(__file__).resolve().parent / "outputs" / "meoh" / "_runtime_logs")
        self.log_dir = runtime_log_dir
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._setup_logging()

    def _setup_logging(self):
        """Setup logging."""
        self.log_file = self.log_dir / f"meoh_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        with open(self.log_file, 'w') as f:
            f.write("=== MEOH-CMA/FS Integrated Execution Log ===\n\n")

    def _log(self, message: str):
        """Log message."""
        print(message)
        with open(self.log_file, 'a') as f:
            f.write(message + "\n")

    def _sample_and_evaluate(self, prompt: str, operator: str) -> Optional[Individual]:
        """Sample from LLM and evaluate."""
        if self.sample_count >= self.max_sample_nums:
            return None

        try:
            # Generate code
            code = self.agent.generate_code_from_prompt(prompt, generation=self.generation, operator=operator)
            self.sample_count += 1

            # Validate
            val = CodeValidator.validate_all(code)
            if not val['is_valid']:
                self._log(f"    [Validation FAIL] {val['errors']}")
                return None

            # Check duplicate
            is_dup, sim, _ = DuplicateDetector.is_duplicate(code, self.codes_history)
            if is_dup:
                self._log(f"    [Duplicate] sim={sim:.2%}")
                # Save duplicate code separately but don't process further
                self.duplicate_codes_history.append({
                    'generation': self.generation,
                    'operator': operator,
                    'code': code,
                    'code_length': len(code),
                    'similarity': sim,
                    'is_valid': True,  # It passed validation before we detected it as duplicate
                })
                return None
            self.codes_history.append(code)

            # Execute
            tour = GreedySolver.execute(code, self.n_cities, self.dist_matrix)
            if tour is None:
                self._log(f"    [Execution FAIL]")
                return None

            # Evaluate with 2-opt
            if USE_2OPT:
                tour = two_opt(tour, self.dist_matrix)
            
            metrics = SolutionEvaluator.evaluate(tour, self.dist_matrix, self.best_known)
            
            individual = Individual(
                code=code,
                gap_pct=metrics['gap_pct'],
                code_length=len(code),
                generation=self.generation,
                operator=operator,
                tour=tour,
            )
            individual.update_score()
            
            self._log(f"    [{operator}] gap={individual.gap_pct:.2f}%, code_len={individual.code_length}")
            return individual

        except Exception as e:
            self._log(f"    [Error] {e}")
            return None

    def _init_population(self):
        """Initialize population with I1 operator."""
        self._log(f"\n--- Initialization (I1 Operator) ---")
        init_start = time.perf_counter()

        init_attempts = 0
        max_init_attempts = MAX_SAMPLE_NUMS  # Allow using all budget if needed
        
        while len(self.population) < self.pop_size and self.sample_count < self.max_sample_nums and init_attempts < max_init_attempts:
            init_attempts += 1
            prompt = MEoHPrompts.get_prompt_i1()
            individual = self._sample_and_evaluate(prompt, "I1")
            if individual:
                self.population.add(individual)
                self.all_solutions.append(individual)
                self._log(f"  Population size: {len(self.population)}/{self.pop_size}")
            else:
                self._log(f"  [Init attempt {init_attempts}] Skipped")

        self.iteration_time_records.append(
            {
                'iteration': 0,
                'phase': 'initialization',
                'iteration_total_time_s': round(time.perf_counter() - init_start, 6),
            }
        )

    def _evolve_generation(self):
        """Evolve one generation with E1, E2, M1, M2 operators."""
        self.generation += 1
        gen_start = time.perf_counter()
        self._log(f"\n--- Generation {self.generation} ---")

        # E1: Totally different
        if self.sample_count < self.max_sample_nums:
            parents = self.population.select_parents(self.selection_num)
            if parents:
                parent_codes = [p.code for p in parents]
                prompt = MEoHPrompts.get_prompt_e1(parent_codes)
                ind = self._sample_and_evaluate(prompt, "E1")
                if ind:
                    self.population.add(ind)
                    self.all_solutions.append(ind)
                    self.population.update_population()

        # E2: Motivated variant
        if self.sample_count < self.max_sample_nums:
            parents = self.population.select_parents(self.selection_num)
            if parents:
                parent_codes = [p.code for p in parents]
                prompt = MEoHPrompts.get_prompt_e2(parent_codes)
                ind = self._sample_and_evaluate(prompt, "E2")
                if ind:
                    self.population.add(ind)
                    self.all_solutions.append(ind)
                    self.population.update_population()

        # M1: Algorithm mutation
        if self.sample_count < self.max_sample_nums:
            parent = self.population.select_parents(1)
            if parent:
                prompt = MEoHPrompts.get_prompt_m1(parent[0].code)
                ind = self._sample_and_evaluate(prompt, "M1")
                if ind:
                    self.population.add(ind)
                    self.all_solutions.append(ind)
                    self.population.update_population()

        # M2: Parameter mutation
        if self.sample_count < self.max_sample_nums:
            parent = self.population.select_parents(1)
            if parent:
                prompt = MEoHPrompts.get_prompt_m2(parent[0].code)
                ind = self._sample_and_evaluate(prompt, "M2")
                if ind:
                    self.population.add(ind)
                    self.all_solutions.append(ind)
                    self.population.update_population()

        self.iteration_time_records.append(
            {
                'iteration': self.generation,
                'phase': 'evolution',
                'iteration_total_time_s': round(time.perf_counter() - gen_start, 6),
            }
        )

    def run(self):
        """Run MEOH algorithm."""
        self._log("\n" + "=" * 70)
        self._log("MEOH-CMA/FS INTEGRATED ALGORITHM START")
        self._log("=" * 70)
        self._log(f"Population size: {self.pop_size}")
        self._log(f"Max generations: {self.max_generations}")
        self._log(f"Max samples: {self.max_sample_nums}")
        self._log(f"2-opt enabled: {USE_2OPT}")

        # Initialize
        self._init_population()
        if len(self.population) < self.selection_num:
            self._log("ERROR: Cannot initialize sufficient population")
            return ([], self.all_solutions)  # 返回空种群列表

        # Evolve
        while self.generation < self.max_generations and self.sample_count < self.max_sample_nums:
            self._evolve_generation()

        # Final results
        self._log(f"\n--- Final Results ---")
        self._log(f"Total samples: {self.sample_count}")
        self._log(f"Total generations: {self.generation}")
        self._log(f"Final population size: {len(self.population)}")

        # Pareto front
        objectives = [('gap_pct', 'min'), ('code_length', 'min')]
        pareto_front = ParetoSelector.find_pareto_front(
            [{'gap_pct': ind.gap_pct, 'code_length': ind.code_length} 
             for ind in self.population.individuals],
            objectives
        )
        self._log(f"Pareto front size: {len(pareto_front)}")

        if self.population.individuals:
            best = min(self.population.individuals, key=lambda x: x.gap_pct)
            self._log(f"\nBest Individual:")
            self._log(f"  Gap: {best.gap_pct:.2f}%")
            self._log(f"  Code length: {best.code_length}")
            self._log(f"  Operator: {best.operator}")
            self._log(f"  Code:\n{best.code}")

        self._log(f"\nLog file: {self.log_file}")
        return self.population.individuals, self.all_solutions


# ============================================================
# Section 7: TSPLIB Data (eil51, same as CMA-FS)
# ============================================================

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

OPTIMAL_EIL51 = 426

coords, n_cities = TSPLoader.load_tsp_from_text(EIL51_TEXT)
dist_matrix = DistanceCalculator.euclidean_distance_matrix(coords)

print(f'eil51 loaded: {n_cities} cities, optimal={OPTIMAL_EIL51}')
print()


# ============================================================
# Section 8: Main Execution
# ============================================================

if __name__ == '__main__':
    print(f'\nInitializing MEOH...')

    # Create agent
    agent = AlgorithmAgent(api_key=API_KEY, model=MODEL, host_url=HOST_URL)

    # Create and run MEOH
    meoh = MEoH(
        agent=agent,
        dist_matrix=dist_matrix,
        n_cities=n_cities,
        best_known=OPTIMAL_EIL51,
        max_generations=MAX_GENERATIONS,
        max_sample_nums=MAX_SAMPLE_NUMS,
        pop_size=POP_SIZE,
        selection_num=SELECTION_NUM,
    )

    population, all_solutions = meoh.run()

    print('\n' + '=' * 70)
    print('ANALYSIS (NO DIRECT PLOTTING)')
    print('=' * 70)

    gaps = [s.gap_pct for s in all_solutions] if all_solutions else []
    operators: Dict[str, int] = {}
    for s in all_solutions:
        operators[s.operator] = operators.get(s.operator, 0) + 1

    if all_solutions:
        print(f'\nGenerated solutions: {len(all_solutions)}')
        print(f'Gap range: {min(gaps):.2f}% to {max(gaps):.2f}%')
        print(f'Avg gap: {np.mean(gaps):.2f}%')
        print(f'Operators used: {operators}')

    results = {
        'parameters': {
            'max_generations': MAX_GENERATIONS,
            'max_sample_nums': MAX_SAMPLE_NUMS,
            'pop_size': POP_SIZE,
            'use_2opt': USE_2OPT,
        },
        'statistics': {
            'total_solutions': len(all_solutions),
            'avg_gap': float(np.mean(gaps)) if gaps else None,
            'min_gap': float(min(gaps)) if gaps else None,
            'max_gap': float(max(gaps)) if gaps else None,
            'operators': operators,
            'algorithm_reproducibility': float(np.mean([1.0 if s.tour else 0.0 for s in all_solutions])) if all_solutions else None,
            'code_conciseness': float(np.mean([1.0 / max(len(s.code), 1) for s in all_solutions])) if all_solutions else None,
            'n_duplicates': len(meoh.duplicate_codes_history),
            'duplicate_reject_rate': 0.0,  # Duplicates are saved, not rejected
            'execution_failure_rate': None,
            'iteration_total_time_s': meoh.iteration_time_records,
        },
        'all_solutions': [
            {
                'gap_pct': float(sol.gap_pct),
                'code_length': sol.code_length,
                'operator': sol.operator,
                'generation': sol.generation,
                'code': sol.code,
                'tour': sol.tour,
            }
            for sol in all_solutions
        ],
        'final_population': [
            {
                'gap_pct': float(sol.gap_pct),
                'code_length': sol.code_length,
                'operator': sol.operator,
                'generation': sol.generation,
                'code': sol.code,
            }
            for sol in population
        ],
        'prompt_interactions': PROMPT_INTERACTIONS,
        'token_usage_records': TOKEN_USAGE_RECORDS,
    }

    store = ResultStore(script_name='meoh', base_dir=Path(__file__).resolve().parent / 'outputs')
    store.save_run_meta({'note': '暂不直接出图，仅保存绘图所需数据'})

    # 执行日志
    store.save_text('execution_logs', 'execution_log', f"total_solutions={len(all_solutions)}\noperators={operators}")

    # 算法（MEOH按要求留空）
    store.save_json('algorithms', 'meoh_algorithm_placeholder', {'algorithm_overview': '', 'algorithm_steps': []})

    # 纯代码（含种群）
    store.save_json(
        'pure_code',
        'all_generated_codes',
        {
            'all_solutions_codes': [sol.code for sol in all_solutions],
            'population_codes': [sol.code for sol in population],
        },
    )

    # 重复代码（保存但不参与后续处理）
    if meoh.duplicate_codes_history:
        store.save_json(
            'pure_code',
            'duplicate_codes',
            {
                'duplicate_codes': meoh.duplicate_codes_history,
                'note': 'These codes are similar to previously accepted codes and are saved but not used in further processing',
            },
        )

    # 代码求解结果数据
    store.save_json('solver_data', 'solver_data', results)

    # prompt交互
    store.save_json(
        'prompt_interactions',
        'prompt_and_response',
        {
            'interactions': PROMPT_INTERACTIONS,
            'token_usage': TOKEN_USAGE_RECORDS,
        },
    )

    # 评估记录
    generation_token_sums: Dict[int, int] = {}
    for rec in TOKEN_USAGE_RECORDS:
        gen = rec.get('generation')
        tok = rec.get('total_tokens')
        if isinstance(gen, int) and isinstance(tok, int):
            generation_token_sums[gen] = generation_token_sums.get(gen, 0) + int(tok)
    token_usage_per_iteration_total = [
        {'iteration': gen, 'total_tokens': generation_token_sums[gen]}
        for gen in sorted(generation_token_sums.keys())
    ]

    eval_payload = {
        'distance_to_optimal_pct': [{'generation': s.generation, 'gap_pct': float(s.gap_pct)} for s in all_solutions],
        'token_usage_per_dialog': TOKEN_USAGE_RECORDS,
        'token_usage_per_iteration_total': token_usage_per_iteration_total,
        'iteration_total_time_s': results['statistics'].get('iteration_total_time_s'),
        'algorithm_reproducibility': results['statistics'].get('algorithm_reproducibility'),
        'code_conciseness': results['statistics'].get('code_conciseness'),
        'duplicate_reject_rate': results['statistics'].get('duplicate_reject_rate'),
        'execution_failure_rate': results['statistics'].get('execution_failure_rate'),
    }
    store.save_json('evaluations', 'evaluation_metrics', eval_payload)

    # 绘图数据（仅保存）
    plot_data = {
        'generation_vs_gap': [{'generation': s.generation, 'gap_pct': float(s.gap_pct)} for s in all_solutions],
        'operator_vs_gap': [
            {'operator': s.operator, 'gap_pct': float(s.gap_pct)} for s in all_solutions
        ],
    }
    store.save_json('plot_data', 'plot_ready_data', plot_data)

    print(f"Outputs saved under: {store.run_root}")
    print('\n' + '=' * 70)
    print('EXECUTION COMPLETE')
    print('=' * 70)

