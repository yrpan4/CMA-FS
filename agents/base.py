"""Agent base classes supporting multiple LLM backends."""
from agents.llm_client import (
    AbstractLLMClient, BackendType, ModelLoadingMode, ClientFactory
)
from agents.model_manager import get_model_manager
from config import settings
from logger import logger


class BaseAgent:
    """Base class for all agents with backend support."""
    
    def __init__(self, agent_type: str, backend_type: BackendType = None):
        """
        Initialize base agent.
        
        Args:
            agent_type: Unique identifier for this agent
            backend_type: Type of backend to use (defaults to config)
        """
        self.agent_type = agent_type
        self.backend_type = backend_type
        self.client = None
        self._init_client()
    
    def _init_client(self) -> None:
        """Initialize LLM client based on configuration."""
        # Get loading mode from settings
        loading_mode = ModelLoadingMode.LAZY
        if hasattr(settings, 'model_loading_mode'):
            if settings.model_loading_mode.lower() == "persistent":
                loading_mode = ModelLoadingMode.PERSISTENT
        
        # Determine backend type
        if self.backend_type is None:
            backend_config_key = f"{self.agent_type}_backend"
            if hasattr(settings, backend_config_key):
                backend_name = getattr(settings, backend_config_key)
                self.backend_type = BackendType[backend_name.upper()]
            else:
                self.backend_type = BackendType.API
        
        # Build configuration dict for the backend
        config = self._build_backend_config()
        
        # Create client
        self.client = ClientFactory.create_client(
            self.backend_type,
            config,
            agent_type=self.agent_type,
            loading_mode=loading_mode
        )
        
        # Register with model manager
        model_manager = get_model_manager(loading_mode)
        model_manager.register_client(self.agent_type, self.client)
        
        logger.info(f"Initialized {self.agent_type} with {self.backend_type.value} backend")
    
    def _build_backend_config(self) -> dict:
        """Build backend configuration based on backend type."""
        if self.backend_type == BackendType.API:
            return {
                "api_url": getattr(settings, f"{self.agent_type}_api_url", settings.algorithm_agent_api_url),
                "api_key": getattr(settings, f"{self.agent_type}_api_key", settings.algorithm_agent_api_key),
                "model": getattr(settings, f"{self.agent_type}_model", settings.algorithm_agent_model),
            }
        
        elif self.backend_type == BackendType.LLAMA_CPP:
            return {
                "model_path": getattr(settings, f"{self.agent_type}_model_path", ""),
                "n_gpu_layers": getattr(settings, f"{self.agent_type}_n_gpu_layers", 40),
                "n_ctx": getattr(settings, f"{self.agent_type}_n_ctx", 2048),
            }
        
        return {}


class AlgorithmAgent(BaseAgent):
    """Agent for generating TSP heuristic algorithms."""
    
    def __init__(self, backend_type: BackendType = None):
        super().__init__("algorithm_agent", backend_type)
    
    def generate_algorithm(self, iteration: int) -> str:
        """
        Generate a new heuristic algorithm.
        
        Args:
            iteration: current iteration number
        
        Returns:
            Algorithm description
        """
        from prompts import prompt_loader
        
        prompt = prompt_loader.load_prompt("algorithm_agent")
        
        messages = [
            {
                "role": "system",
                "content": "You are an expert in combinatorial optimization and TSP algorithms. "
                          "Generate creative and novel heuristic approaches.",
            },
            {
                "role": "user",
                "content": f"{prompt}\n\nIteration: {iteration}",
            }
        ]
        
        response = self.client.call(messages, temperature=0.9, max_tokens=1000)
        
        # Extract ALGORITHM block if present
        if "```" in response:
            parts = response.split("```")
            for part in parts:
                if part.strip().startswith("ALGORITHM"):
                    algorithm = part.split("\n", 1)[1].strip()
                    if algorithm:
                        return algorithm
        
        logger.warning("No ALGORITHM block found in response, using full response")
        return response


class CodeAgent(BaseAgent):
    """Agent for generating executable TSP solver code."""
    
    def __init__(self, backend_type: BackendType = None):
        super().__init__("code_agent", backend_type)
    
    def generate_code(self, algorithm_description: str, iteration: int) -> str:
        """
        Generate Python code implementing the algorithm.
        
        Args:
            algorithm_description: description of the algorithm
            iteration: current iteration number
        
        Returns:
            Executable Python code
        """
        from prompts import prompt_loader
        
        prompt_template = prompt_loader.load_prompt("code_agent")
        prompt = prompt_loader.render_prompt(
            prompt_template,
            algorithm_description=algorithm_description
        )
        
        messages = [
            {
                "role": "system",
                "content": prompt_loader.load_prompt("code_agent_system"),
            },
            {
                "role": "user",
                "content": f"{prompt}\n\nIteration: {iteration}",
            }
        ]
        
        response = self.client.call(messages, temperature=0.3, max_tokens=1500)
        
        # Extract code from python block if present
        if "```python" in response:
            parts = response.split("```python")
            if len(parts) > 1:
                code = parts[1].split("```")[0].strip()
                return code
        elif "```" in response:
            parts = response.split("```")
            if len(parts) > 1:
                code = parts[1].strip()
                return code
        
        logger.warning("No code block found, using full response")
        return response


class TestAgent(BaseAgent):
    """Agent for evaluating generated solutions."""
    
    def __init__(self, backend_type: BackendType = None):
        super().__init__("test_agent", backend_type)
    
    def test_solution(self, 
                     code: str, 
                     coordinates_shape: tuple,
                     iteration: int) -> dict:
        """
        Test TSP solution via LLM analysis.
        
        Args:
            code: the solver code to test
            coordinates_shape: shape of test data
            iteration: current iteration
        
        Returns:
            Test results
        """
        from prompts import prompt_loader
        
        prompt_template = prompt_loader.load_prompt("test_agent")
        prompt = prompt_loader.render_prompt(
            prompt_template,
            code=code
        )
        
        messages = [
            {
                "role": "user",
                "content": prompt,
            }
        ]
        
        response = self.client.call(messages, temperature=0.1, max_tokens=500)
        
        # Parse response for metrics
        results = {
            "iteration": iteration,
            "code_analysis": response,
            "tested": True,
        }
        
        return results
