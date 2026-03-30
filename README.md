# CMA-FS: TSP Heuristic Algorithm Generation System

## Project Overview

**CMA-FS** (Compositional Multi-Agent FunSearch) is an intelligent system for automatically generating novel heuristic algorithms for the Traveling Salesman Problem (TSP). The system leverages Large Language Models (LLMs) and the ReAct (Reasoning + Acting) pattern to iteratively create, validate, and optimize TSP solving algorithms.

### Key Features

- **Automated Algorithm Generation**: Uses LLM agents to generate novel heuristic algorithms without manual intervention
- **Multi-Backend Support**: Supports both API-based (GPT-4o-mini) and local LLM backends (llama.cpp)
- **Automatic Code Generation & Validation**: Generates executable Python code from algorithm descriptions with syntax and semantic validation
- **Intelligent Duplicate Detection**: Prevents generation of similar algorithms using similarity-based filtering
- **Pareto Front Optimization**: Maintains non-dominated solutions across multiple objectives (solution quality vs. code length)
- **Token Monitoring**: Tracks and reports API token consumption and costs
- **Comprehensive Logging**: Detailed logging of all workflow steps and results

## Project Architecture

### System Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                      TSP Workflow Orchestrator                   │
│                    (workflow/graph.py - TSPWorkflow)             │
└────────────────────────────┬────────────────────────────────────┘
                             │
        ┌────────────────────┼────────────────────┐
        │                    │                    │
        ▼                    ▼                    ▼
   ┌─────────────┐   ┌──────────────┐   ┌──────────────────┐
   │  Algorithm  │   │   Code       │   │    TSP Data      │
   │   Agent     │   │   Agent      │   │    Loader        │
   └─────────────┘   └──────────────┘   └──────────────────┘
        │                    │                    │
        └────────────────────┼────────────────────┘
                             │
        ┌────────────────────┼────────────────────┐
        │                    │                    │
        ▼                    ▼                    ▼
   ┌─────────────────┐ ┌──────────────┐  ┌──────────────────┐
   │ Code Validator  │ │ Duplicate    │  │  Solution        │
   │                 │ │ Detector     │  │  Evaluator       │
   └─────────────────┘ └──────────────┘  └──────────────────┘
        │                    │                    │
        └────────────────────┼────────────────────┘
                             │
                             ▼
                   ┌──────────────────────┐
                   │  Pareto Selector     │
                   │  (pareto_selector)   │
                   └──────────────────────┘
                             │
                             ▼
                   ┌──────────────────────┐
                   │  Memory Storage      │
                   │  (Algorithm + Code)  │
                   └──────────────────────┘
```

## Directory Structure

```
CMA-FS/
├── main.py                          # Entry point
├── pyproject.toml                   # Project configuration
├── requirements.txt                 # Python dependencies
│
├── agents/                          # LLM-powered agents
│   ├── __init__.py
│   ├── base.py                     # Base agent classes (AlgorithmAgent, CodeAgent)
│   ├── algorithm_agent.py           # Algorithm generation agent
│   ├── llm_client.py               # LLM client abstraction (API & local)
│   └── model_manager.py            # Model lifecycle management
│
├── workflow/                        # Main workflow orchestration
│   ├── __init__.py
│   ├── graph.py                    # TSPWorkflow class (main orchestrator)
│   └── states.py                   # WorkflowState dataclass
│
├── config/                          # Configuration management
│   ├── __init__.py
│   └── settings.py                 # Settings class (loads from .env)
│
├── tsp_solver/                      # TSP utilities
│   ├── __init__.py
│   ├── loader.py                   # TSP file parser & distance calculation
│   ├── evaluator.py                # Solution evaluation metrics
│   └── validators.py               # Solution validation
│
├── validators/                      # Code and solution validators
│   ├── __init__.py
│   ├── code_validator.py           # Code syntax & semantic validation
│   ├── duplicate_detector.py       # Detect duplicate codes
│   └── pareto_selector.py          # Select Pareto-optimal solutions
│
├── prompts/                         # Prompt management
│   ├── __init__.py
│   ├── loader.py                   # Load prompts from templates
│   └── templates/
│       ├── __init__.py
│       └── prompts.py              # Prompt definitions
│
├── tsp_memory/                      # Algorithm & code storage
│   ├── __init__.py
│   └── storage.py                  # Save/load algorithms and codes
│
├── logger/                          # Logging configuration
│   ├── __init__.py
│   └── logging_config.py           # Logger setup
│
├── token_monitor/                   # API token tracking
│   ├── __init__.py
│   ├── api.py                      # OpenAI API token counter
│   ├── models.py                   # Token models
│   ├── monitor.py                  # Token monitoring
│   └── reporter.py                 # Token usage reports
│
├── dataset/TSPLIB/                  # TSP benchmark instances
│   ├── eil51.tsp                   # Small instance (51 cities)
│   ├── kroA100.tsp                 # Medium instance
│   ├── lin318.tsp                  # Large instance
│   └── ... (40+ instances)
│
├── memory/                          # Generated outputs storage
│   ├── generated_algorithms/        # Saved algorithms
│   └── generated_codes/             # Generated codes with results
│
├── logs/                            # Execution logs and results
│   └── results_*.json              # JSON results from each run
│
└── models/                          # Local LLM models (optional)
    └── qwen2.5-coder-7b.gguf      # Llama.cpp compatible model
```

## Module Functions and Call Chain

### 1. **Workflow Orchestration** (`workflow/`)

#### TSPWorkflow Class (workflow/graph.py)

- **`__init__()`**: Initialize workflow, load TSP data, setup agents
  - Calls: `TaskAlgorithmAgent()`, `LocalCodeAgent()`, `TSPLoader.load_tsp()`, `DistanceCalculator.euclidean_distance_matrix()`

- **`run(max_iterations)`**: Execute the main workflow loop (Steps 1-5)
  - Returns: Dictionary with results and Pareto front

**Workflow Steps:**

| Step | Function | Purpose | Key Operations |
|------|----------|---------|-----------------|
| 1 | `step_1_generate_algorithm()` | Generate novel heuristic | LLM call, save algorithm |
| 2 | `step_2_generate_code()` | Convert algorithm to code | LLM call, syntax validation |
| 3 | `step_3_check_duplication()` | Avoid similar solutions | Similarity check, filter |
| 4 | `step_4_execute_and_evaluate()` | Run code and evaluate | Execute, compute metrics |
| 5 | `step_5_pareto_selection()` | Select best solutions | Build Pareto front |

**Function Call Chain:**
```
run() 
  → initialize_state()
      → step_1_generate_algorithm()
          → algorithm_agent.generate_algorithm()
              → LLMClient.call()
              → algorithm_storage.save_algorithm()
      → step_2_generate_code()
          → code_agent.generate_code()
              → LLMClient.call()
              → CodeValidator.validate_all()
      → step_3_check_duplication()
          → DuplicateDetector.is_duplicate()
              → semantic_similarity()
      → step_4_execute_and_evaluate()
          → _execute_tsp_solver()
              → evaluator.evaluate_solution()
              → DistanceCalculator.tour_distance()
              → code_storage.save_code()
      → step_5_pareto_selection()
          → ParetoSelector.select()
          → ParetoSelector.update_best_solution()
```

### 2. **Agent System** (`agents/`)

#### BaseAgent (agents/base.py)

- **`_init_client()`**: Initialize LLM client based on backend type
  - Supports: API (OpenAI), Llama.cpp, GPU backends
  - Calls: `ClientFactory.create_client()`

#### AlgorithmAgent (agents/base.py)

- **`generate_algorithm(iteration)`**: Generate new TSP heuristic
  - LLM prompt: "Generate a novel TSP algorithm"
  - Returns: Algorithm description text

#### TaskAlgorithmAgent (agents/algorithm_agent.py)

- **`generate_algorithm(iteration, previous_rejected)`**: Enhanced version with rejection history
  - Filters out previous failed attempts
  - Increases temperature for diversity
  - Returns: Plain text algorithm

#### CodeAgent (agents/base.py)

- **`generate_code(algorithm, iteration)`**: Convert algorithm to executable Python
  - Required function signature: `select_next_node(current_node, unvisited_nodes, distance_matrix)`
  - Returns: Python code string

#### LocalCodeAgent (agents/algorithm_agent.py)

- **`generate_code(algorithm, iteration)`**: Local version using llama.cpp backend
  - Optimized for code generation
  - Returns: Executable Python code

### 3. **Validation System** (`validators/`)

#### CodeValidator (validators/code_validator.py)

- **`validate_syntax(code)`**: Check Python syntax validity
  - Uses AST parsing
  - Returns: (bool, error_message)

- **`validate_function_signature(code)`**: Check required function exists
  - Verifies: `select_next_node(current_node, unvisited_nodes, distance_matrix)`
  - Returns: (bool, error_message)

- **`validate_all(code)`**: Run all validations
  - Returns: {"is_valid": bool, "errors": []}

#### DuplicateDetector (validators/duplicate_detector.py)

- **`is_duplicate(code, codes_history, threshold)`**: Check for similar code
  - Uses semantic or syntactic similarity
  - Returns: (is_duplicate, similarity_score, similar_index)

#### ParetoSelector (validators/pareto_selector.py)

- **`select(solutions)`**: Select non-dominated solutions
  - Minimizes: solution distance
  - Minimizes: code length
  - Returns: List of Pareto-optimal solutions

- **`update_best_solution(solutions)`**: Track best solution so far
  - Returns: Best solution dict

### 4. **TSP Solver Utilities** (`tsp_solver/`)

#### TSPLoader (tsp_solver/loader.py)

- **`load_tsp(filename)`**: Parse TSP file
  - Returns: (coordinates, num_nodes)

#### DistanceCalculator (tsp_solver/loader.py)

- **`euclidean_distance_matrix(coordinates)`**: Compute distance matrix
  - Returns: numpy array (NxN)

- **`tour_distance(tour, distance_matrix)`**: Calculate total tour distance
  - Returns: float

#### SolutionEvaluator (tsp_solver/evaluator.py)

- **`evaluate_solution(tour, distance_matrix, best_known)`**: Evaluate quality
  - Returns: {"total_distance": float, "gap_percentage": float, "is_valid": bool, ...}

### 5. **Memory Storage** (`tsp_memory/`)

#### Algorithm Storage

- **`save_algorithm(algorithm, iteration, metadata)`**: Store algorithm
  - Saves to: `memory/generated_algorithms/`

- **`load_algorithm(filename)`**: Retrieve algorithm

#### Code Storage

- **`save_code(code, algorithm, iteration, metrics)`**: Store generated code with results
  - Saves to: `memory/generated_codes/`

- **`load_code(filename)`**: Retrieve code

### 6. **Token Monitoring** (`token_monitor/`)

#### TokenMonitor (token_monitor/monitor.py)

- **`start_session()`**: Begin token tracking

- **`log_token_usage(messages, response, model)`**: Record API call
  - Calculates tokens using OpenAI tokenizer

#### TokenReporter (token_monitor/reporter.py)

- **`generate_report()`**: Create usage summary
  - Returns: {"total_tokens": int, "total_cost": float, ...}

## Workflow Execution Flow

### Workflow Diagram

```
START
  │
  ├─→ Initialize Workflow
  │     ├─ Load TSP data
  │     ├─ Initialize agents
  │     └─ Start token monitor
  │
  └─→ Loop (max_iterations times)
        │
        ├─ Step 1: Generate Algorithm ✨
        │   └─ Use LLM to create novel algorithm
        │
        ├─ Step 2: Generate Code 🔨
        │   ├─ Convert algorithm to Python code
        │   └─ Validate syntax & signature
        │
        ├─ Step 3: Check Duplication 🔍
        │   ├─ Compare with previous codes
        │   └─ Reject if too similar (>80% similarity)
        │
        ├─ Step 4: Execute & Evaluate 🏃
        │   ├─ Run algorithm on TSP instance
        │   └─ Calculate quality metrics (distance, gap %)
        │
        ├─ Step 5: Pareto Selection 📊
        │   └─ Maintain best solutions (quality vs. code length)
        │
        └─ Next Iteration...
  
  Final: Generate Report
    ├─ Summary statistics
    ├─ Best solutions found
    ├─ Pareto front
    └─ Token usage report
```

## Getting Started

### Prerequisites

- Python 3.11+
- pip or conda
- OpenAI API key (for GPT-4o backend)
- (Optional) Local LLM model for llama.cpp backend

### Installation

1. **Clone and setup**:
   ```bash
   cd CMA-FS
   pip install -r requirements.txt
   ```

2. **Configure environment** (create `.env`):
   ```env
   # Algorithm Agent (API backend)
   ALGORITHM_AGENT_BACKEND=api
   ALGORITHM_AGENT_API_URL=api.chatanywhere.org
   ALGORITHM_AGENT_API_KEY=your-api-key-here
   ALGORITHM_AGENT_MODEL=gpt-4o-mini
   
   # Code Agent (llama.cpp backend)
   CODE_AGENT_BACKEND=llama_cpp
   CODE_AGENT_MODEL_PATH=./models/qwen2.5-coder-7b.gguf
   CODE_AGENT_N_GPU_LAYERS=40
   CODE_AGENT_N_CTX=2048
   
   # TSP Configuration
   TSP_TEST_FILE=dataset/TSPLIB/eil51.tsp
   TSP_BEST_SOLUTION=426
   
   # Other settings
   LOG_LEVEL=INFO
   DUPLICATE_THRESHOLD=0.8
   MODEL_LOADING_MODE=persistent
   ```

3. **Run the system**:
   ```bash
   python main.py
   ```

### Configuration Options

| Setting | Type | Default | Description |
|---------|------|---------|-------------|
| `ALGORITHM_AGENT_BACKEND` | str | api | Backend: `api`, `llama_cpp`, `gpu` |
| `ALGORITHM_AGENT_MODEL` | str | gpt-4o-mini | Model name (if API) |
| `DUPLICATE_THRESHOLD` | float | 0.8 | Similarity threshold (0-1) |
| `TSP_TEST_FILE` | str | dataset/TSPLIB/eil51.tsp | TSP instance file |
| `TSP_BEST_SOLUTION` | int | 426 | Known best solution for gap calculation |
| `MODEL_LOADING_MODE` | str | persistent | Load mode: `lazy` or `persistent` |

## Output Files

### Results
- **Location**: `logs/results_YYYYMMDD_HHMMSS.json`
- **Content**: Complete workflow results including solutions history and Pareto front

### Algorithms
- **Location**: `memory/generated_algorithms/`
- **Format**: `.txt` files with algorithm descriptions

### Generated Code
- **Location**: `memory/generated_codes/`
- **Format**: `.py` files with executable TSP solver code

## Key Classes and Interfaces

### WorkflowState
```python
@dataclass
class WorkflowState:
    iteration: int
    current_algorithm: str
    current_code: str
    code_valid: bool
    code_duplicated: bool
    tour: List[int]
    solution_distance: float
    gap_percentage: float
    solutions_history: List[Dict]
    pareto_front: List[Dict]
    best_solution: Dict
    continue_iterating: bool
```

### Evaluation Metrics
```python
{
    "total_distance": 1234.5,      # Tour distance
    "best_known_solution": 1000,   # Benchmark
    "gap_percentage": 23.45,        # (computed - best) / best %
    "is_valid": True,               # All nodes visited once
    "num_cities": 51                # Problem size
}
```

## Performance Considerations

1. **Token Usage**: Monitor API costs for large-scale experiments
   - Algorithm generation: ~500-800 tokens per iteration
   - Code generation: ~1000-1500 tokens per iteration

2. **Execution Time**: Depends on TSP instance size
   - Small (< 100 cities): < 1 second per solution
   - Medium (100-500 cities): 1-5 seconds per solution
   - Large (> 500 cities): 5+ seconds per solution

3. **Memory**: Store algorithms and codes locally to avoid repeated generations

## Testing

Run tests with pytest:
```bash
pytest tests/ -v
```

## Future Enhancements

- [ ] Support for other combinatorial optimization problems (VRP, JSSP)
- [ ] Reinforcement learning feedback loop for algorithm generation
- [ ] Distributed workflow execution
- [ ] Web UI for visualization and monitoring
- [ ] Benchmark comparison across problem instances

## Citation

If you use this system in research, please cite:

```bibtex
@software{cmafs2024,
  title={CMA-FS: TSP Heuristic Algorithm Generation System},
  author={Your Name},
  year={2024},
  url={https://github.com/your-repo}
}
```

## License

MIT License - See LICENSE file for details

## Contact

For questions or issues, please open an issue on GitHub or contact the development team.

---

**Last Updated**: March 30, 2024
