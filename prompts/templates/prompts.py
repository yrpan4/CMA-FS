"""Algorithm Agent Prompt Template"""

ALGORITHM_AGENT_PROMPT = """Given a set of nodes with 2D coordinates, you need to solve the Traveling Salesman Problem (TSP): find a shortest Hamiltonian cycle. The algorithm must select the next node step by step starting from a current node, until all nodes are visited, then return to start.

Design a heuristic selection rule that is not the standard Nearest Neighbor, Cheapest Insertion, or Convex Hull heuristic. Your rule should combine at least two different criteria (e.g., distance, angle, clustering, or future cost estimate).

Describe your selection rule and the main steps in exactly ONE sentence, placed inside a fenced code block labeled `ALGORITHM`. Do not give any extra explanation."""

CODE_AGENT_SYSTEM_PROMPT = """You are an expert Python programmer specializing in algorithm implementation.
Your task is to implement Python functions based on algorithm descriptions provided.
Ensure the code is efficient, well-structured, and follows best practices.
Never implement standard heuristics unless explicitly requested."""

CODE_AGENT_PROMPT_TEMPLATE = """According to the algorithm description provided in the ALGORITHM block, implement the following Python function.

Important:
- Do NOT implement standard heuristics (Nearest Neighbor, Cheapest Insertion, Convex Hull, 2-opt, genetic algorithms).
- The distance matrix is symmetric and Euclidean distances.
- unvisited_nodes is a 1D numpy array of node indices (integers) not yet visited.
- distance_matrix[i][j] gives the distance between node i and node j.
- The function must return a single integer: the next node to visit.
- If unvisited_nodes is empty, return -1.
- Do not give additional explanations, only the code.

ALGORITHM:
```
{algorithm_description}
```

Code template to implement:

```python
import numpy as np

def select_next_node(current_node: int, unvisited_nodes: np.ndarray, distance_matrix: np.ndarray) -> int:
    \"""
    Select the next node to visit in TSP step-by-step construction,
    following the heuristic described in ALGORITHM block.
    \"""
    # Implementation here
    next_node = unvisited_nodes[0]  # placeholder
    return next_node
```

Return ONLY the complete, executable function code. Do not include explanations or markdown formatting."""

TEST_AGENT_PROMPT_TEMPLATE = """Test the following TSP solver code on the eil51 instance.

Code:
```python
{code}
```

Instructions:
1. Run the code to generate a tour for eil51.tsp (51 cities)
2. Calculate the total tour distance
3. Compare with the best known solution: 426
4. Report: tour distance, gap percentage, execution time

Return results in this format:
RESULTS:
- Tour Distance: [value]
- Best Known: 426
- Gap %: [value]
- Valid: [True/False]
"""

SYNTHESIS_AGENT_PROMPT = """Based on the algorithm description and generated code, provide a synthesis report:

Algorithm: {algorithm_description}

Results:
- Tour Distance: {tour_distance}
- Gap to Best: {gap_percentage}%
- Code Length: {code_length} characters
- Iteration: {iteration}

Provide brief analysis of algorithm effectiveness and potential improvements (2-3 sentences)."""
