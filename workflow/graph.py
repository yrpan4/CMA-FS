"""LangGraph workflow for TSP heuristic generation with ReAct pattern."""
from typing import Dict, Any
import numpy as np
from workflow.states import WorkflowState
from agents import TaskAlgorithmAgent, LocalCodeAgent
from validators import CodeValidator, DuplicateDetector, ParetoSelector
from tsp_solver import TSPLoader, DistanceCalculator, SolutionEvaluator
from tsp_memory import algorithm_storage, code_storage
from config import settings
from logger import logger
from token_monitor import TokenMonitor, TokenReporter


class TSPWorkflow:
    """Main workflow orchestrator for TSP heuristic generation."""
    
    def __init__(self):
        self.algorithm_agent = TaskAlgorithmAgent()
        self.code_agent = LocalCodeAgent()
        self.tsp_loader = TSPLoader()
        self.evaluator = SolutionEvaluator()
        
        # Initialize token monitoring
        self.token_monitor = TokenMonitor()
        self.token_reporter = TokenReporter()
        
        # Load TSP data
        try:
            self.coordinates, self.num_nodes = self.tsp_loader.load_tsp(settings.tsp_test_file)
            self.distance_matrix = DistanceCalculator.euclidean_distance_matrix(self.coordinates)
            logger.info(f"TSP loaded: {self.num_nodes} nodes")
        except Exception as e:
            logger.error(f"Failed to load TSP data: {e}")
            raise
    
    def initialize_state(self) -> WorkflowState:
        """Initialize workflow state and start token monitoring."""
        state = WorkflowState(
            iteration=0,
            max_iterations=settings.duplicate_threshold > 0.9 and 2 or 3,  # Adaptive
        )
        
        # Start token monitoring session
        self.token_monitor.start_session()
        logger.info("Token monitoring session started")
        logger.info("Workflow initialized")
        return state
    
    def step_1_generate_algorithm(self, state: WorkflowState) -> WorkflowState:
        """Step 1: Generate new heuristic algorithm."""
        logger.info(f"=== Iteration {state.iteration + 1} Step 1: Generate Algorithm ===")
        
        try:
            state.iteration += 1
            algorithm = self.algorithm_agent.generate_algorithm(
                state.iteration,
                previous_rejected=state.algorithms_history
            )
            
            state.current_algorithm = algorithm
            state.algorithms_history.append(algorithm)
            
            # Save algorithm
            algorithm_storage.save_algorithm(
                algorithm,
                state.iteration,
                algorithm,
                {"status": "generated"}
            )
            
            logger.info(f"Algorithm generated: {algorithm[:100]}...")
            
        except Exception as e:
            logger.error(f"Algorithm generation failed: {e}")
            state.error_message = str(e)
            state.continue_iterating = False
        
        return state
    
    def step_2_generate_code(self, state: WorkflowState) -> WorkflowState:
        """Step 2: Generate executable code from algorithm."""
        logger.info(f"=== Iteration {state.iteration} Step 2: Generate Code ===")
        
        if not state.current_algorithm:
            logger.error("No algorithm to generate code from")
            state.continue_iterating = False
            return state
        
        try:
            code = self.code_agent.generate_code(
                state.current_algorithm,
                state.iteration
            )
            
            state.current_code = code
            
            # Validate code
            validation = CodeValidator.validate_all(code)
            state.code_valid = validation["is_valid"]
            
            if not state.code_valid:
                logger.warning(f"Code validation failed: {validation}")
                state.continue_iterating = False
                return state
            
            logger.info("Code generated and validated successfully")
            
        except Exception as e:
            logger.error(f"Code generation failed: {e}")
            state.error_message = str(e)
            state.continue_iterating = False
        
        return state
    
    def step_3_check_duplication(self, state: WorkflowState) -> WorkflowState:
        """Step 3: Check for code duplication."""
        logger.info(f"=== Iteration {state.iteration} Step 3: Check Duplication ===")
        
        if not state.current_code:
            return state
        
        try:
            is_dup, similarity, idx = DuplicateDetector.is_duplicate(
                state.current_code,
                state.codes_history,
                threshold=settings.duplicate_threshold
            )
            
            state.code_duplicated = is_dup
            state.duplicate_similarity = similarity
            
            if is_dup:
                logger.warning(f"Duplicate code detected (similarity={similarity:.2%})")
                # Skip to next iteration instead of continuing with this code
                state.continue_iterating = True  # Allow next iteration
                state.current_code = None  # Discard this code
            else:
                state.codes_history.append(state.current_code)
                logger.info("No duplication detected")
            
        except Exception as e:
            logger.error(f"Duplication check failed: {e}")
            state.error_message = str(e)
        
        return state
    
    def step_4_execute_and_evaluate(self, state: WorkflowState) -> WorkflowState:
        """Step 4: Execute code and evaluate solution."""
        logger.info(f"=== Iteration {state.iteration} Step 4: Execute and Evaluate ===")
        
        if not state.current_code or state.code_duplicated:
            logger.info("Skipping execution (code invalid or duplicated)")
            return state
        
        try:
            # Execute the generated code
            tour = self._execute_tsp_solver(state.current_code)
            
            if tour is None:
                logger.warning("Failed to execute TSP solver")
                state.continue_iterating = False
                return state
            
            state.tour = tour
            
            # Evaluate solution
            metrics = self.evaluator.evaluate_solution(
                tour,
                self.distance_matrix,
                settings.tsp_best_solution
            )
            
            state.solution_distance = metrics["total_distance"]
            state.gap_percentage = metrics["gap_percentage"]
            
            # Save code with results
            code_storage.save_code(
                state.current_code,
                state.current_algorithm,
                state.iteration,
                metrics=metrics,
                solution_distance=state.solution_distance
            )
            
            # Record in history
            solution_record = {
                "iteration": state.iteration,
                "algorithm": state.current_algorithm,
                "distance": state.solution_distance,
                "gap_percentage": state.gap_percentage,
                "code_length": len(state.current_code),
                "valid": metrics["is_valid"],
            }
            state.solutions_history.append(solution_record)
            
            logger.info(f"Solution evaluated: distance={state.solution_distance:.2f}, gap={state.gap_percentage:.2f}%")
            
        except Exception as e:
            logger.error(f"Execution or evaluation failed: {e}")
            state.error_message = str(e)
        
        return state
    
    def step_5_pareto_selection(self, state: WorkflowState) -> WorkflowState:
        """Step 5: Update Pareto front."""
        logger.info(f"=== Iteration {state.iteration} Step 5: Pareto Selection ===")
        
        if not state.solutions_history:
            logger.info("No solutions to select from")
            return state
        
        try:
            # Convert to pareto format
            objectives = [
                ("gap_percentage", "min"),  # Minimize gap
                ("code_length", "min"),      # Minimize code length
            ]
            
            pareto_front = ParetoSelector.find_pareto_front(
                state.solutions_history,
                objectives
            )
            
            state.pareto_front = pareto_front
            
            # Select best solution
            if pareto_front:
                best = ParetoSelector.select_best(
                    pareto_front,
                    "gap_percentage",  # Primary: minimize gap
                    "code_length",     # Secondary: minimize code length
                )
                state.best_solution = best
                logger.info(f"Best solution: iteration={best.get('iteration')}, gap={best.get('gap_percentage'):.2f}%")
            
        except Exception as e:
            logger.error(f"Pareto selection failed: {e}")
            state.error_message = str(e)
        
        return state
    
    def step_6_decide_continue(self, state: WorkflowState) -> WorkflowState:
        """Step 6: Decide whether to continue iterating."""
        logger.info(f"=== Iteration {state.iteration} Step 6: Decide Continue ===")
        
        # Check termination conditions
        if state.iteration >= state.max_iterations:
            logger.info(f"Max iterations reached ({state.max_iterations})")
            state.continue_iterating = False
        elif state.error_message:
            logger.info("Error occurred, stopping iteration")
            state.continue_iterating = False
        elif state.best_solution:
            gap = state.best_solution.get("gap_percentage", float('inf'))
            if gap < 5:  # If gap is < 5%, consider it good enough
                logger.info(f"Good solution found (gap {gap:.2f}%), stopping")
                state.continue_iterating = False
        
        logger.info(f"Continue iterating: {state.continue_iterating}")
        return state
    
    def run(self, max_iterations: int = 3) -> Dict[str, Any]:
        """
        Run the complete workflow with token monitoring.
        
        Args:
            max_iterations: maximum number of iterations
        
        Returns:
            Final state dictionary with results
        """
        logger.info("=" * 50)
        logger.info("Starting TSP Heuristic Generation Workflow")
        logger.info("=" * 50)
        
        state = self.initialize_state()
        state.max_iterations = max_iterations
        
        try:
            while state.continue_iterating:
                logger.info(f"\n{'=' * 50}")
                logger.info(f"Starting Iteration {state.iteration + 1}")
                logger.info(f"{'=' * 50}\n")
                
                state = self.step_1_generate_algorithm(state)
                if state.error_message:
                    break
                
                state = self.step_2_generate_code(state)
                if state.error_message:
                    break
                
                state = self.step_3_check_duplication(state)
                
                if not state.code_duplicated:
                    state = self.step_4_execute_and_evaluate(state)
                
                state = self.step_5_pareto_selection(state)
                state = self.step_6_decide_continue(state)
            
            logger.info("\n" + "=" * 50)
            logger.info("Workflow Complete")
            logger.info("=" * 50)
        
        finally:
            # End token monitoring session and save reports
            self._finalize_token_monitoring()
        
        return state.to_dict()
    
    def _finalize_token_monitoring(self):
        """End token monitoring session and save reports."""
        try:
            # End monitoring session
            session_stats = self.token_monitor.end_session()
            
            if session_stats:
                # Save token reports
                from datetime import datetime
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                
                # Save JSON records
                json_records_path = f"logs/token_records_{timestamp}.json"
                self.token_monitor.export_records_to_json(json_records_path)
                
                # Save JSON stats
                json_stats_path = f"logs/token_stats_{timestamp}.json"
                self.token_monitor.export_session_stats_to_json(json_stats_path)
                
                # Save summary report
                summary_report_path = f"logs/token_report_summary_{timestamp}.txt"
                self.token_reporter.save_summary_report(summary_report_path)
                
                # Save detailed report
                detailed_report_path = f"logs/token_report_detailed_{timestamp}.txt"
                self.token_reporter.save_detailed_report(detailed_report_path)
                
                # Print summary to console
                logger.info("\n" + "=" * 70)
                logger.info("TOKEN USAGE SUMMARY")
                logger.info("=" * 70)
                logger.info(f"Total API Calls: {session_stats.total_api_calls}")
                logger.info(f"Successful Calls: {session_stats.successful_calls}")
                logger.info(f"Failed Calls: {session_stats.failed_calls}")
                logger.info(f"Total Tokens: {session_stats.total_tokens:,}")
                logger.info(f"  - Prompt Tokens: {session_stats.total_prompt_tokens:,}")
                logger.info(f"  - Completion Tokens: {session_stats.total_completion_tokens:,}")
                logger.info(f"Estimated Total Cost: ${session_stats.total_cost:.6f}")
                
                # Breakdown by agent
                if session_stats.calls_by_agent:
                    logger.info("\nCalls by Agent:")
                    for agent, count in session_stats.calls_by_agent.items():
                        logger.info(f"  - {agent}: {count} calls")
                
                # Breakdown by model
                if session_stats.calls_by_model:
                    logger.info("\nCalls by Model:")
                    for model, count in session_stats.calls_by_model.items():
                        logger.info(f"  - {model}: {count} calls")
                
                logger.info("=" * 70)
        
        except Exception as e:
            logger.error(f"Error finalizing token monitoring: {e}")
    
    def _execute_tsp_solver(self, code: str) -> list[int] | None:
        """
        Execute generated TSP solver code.
        
        Args:
            code: Python code containing select_next_node function
        
        Returns:
            Complete tour (list of node indices) or None if execution failed
        """
        try:
            # Create execution namespace
            namespace = {"np": np}
            
            # Execute the code to define the function
            exec(code, namespace)
            
            # Get the function
            if "select_next_node" not in namespace:
                logger.error("select_next_node function not found in code")
                return None
            
            select_next_node = namespace["select_next_node"]
            
            # Build tour step by step
            tour = [0]  # Start from node 0
            unvisited = set(range(1, self.num_nodes))
            
            max_steps = self.num_nodes * 2  # Prevent infinite loops
            steps = 0
            
            while unvisited and steps < max_steps:
                current = tour[-1]
                unvisited_array = np.array(list(unvisited), dtype=np.int32)
                
                try:
                    next_node = select_next_node(current, unvisited_array, self.distance_matrix)
                    
                    if next_node == -1 or next_node not in unvisited:
                        logger.warning(f"Invalid next node: {next_node}")
                        break
                    
                    tour.append(next_node)
                    unvisited.remove(next_node)
                
                except Exception as e:
                    logger.error(f"Error executing select_next_node: {e}")
                    return None
                
                steps += 1
            
            if unvisited:
                logger.warning(f"Tour incomplete: {len(unvisited)} nodes unvisited")
                return None
            
            logger.info(f"Tour generated successfully ({len(tour)} nodes)")
            return tour
        
        except Exception as e:
            logger.error(f"Code execution failed: {e}")
            return None
