"""Algorithm-specific agents."""
from agents.base import AlgorithmAgent, CodeAgent
from logger import logger


class TaskAlgorithmAgent(AlgorithmAgent):
    """Specialized algorithm agent with enhanced generation."""
    
    def generate_algorithm(self, iteration: int, previous_rejected: list[str] = None) -> str:
        """
        Generate algorithm with awareness of previous attempts.
        
        Args:
            iteration: current iteration
            previous_rejected: list of previously rejected algorithms
        
        Returns:
            Algorithm description
        """
        from prompts import prompt_loader
        
        prompt = prompt_loader.load_prompt("algorithm_agent")
        
        # Enhance prompt with rejection history if available
        if previous_rejected:
            rejection_info = "\n\nPreviously rejected algorithms (avoid these patterns):\n"
            for i, alg in enumerate(previous_rejected[-3:], 1):  # Last 3 rejections
                rejection_info += f"{i}. {alg[:100]}...\n"
            prompt += rejection_info
        
        messages = [
            {
                "role": "system",
                "content": "You are an expert in TSP and heuristic algorithms. "
                          "Generate novel, creative algorithms NOT seen before.",
            },
            {
                "role": "user",
                "content": f"{prompt}\n\nGeneration #{iteration}. Focus on novelty.",
            }
        ]
        
        response = self.client.call(messages, temperature=0.95, max_tokens=1000)
        
        # Extract ALGORITHM block
        if "```" in response:
            parts = response.split("```")
            for part in parts:
                if "ALGORITHM" in part:
                    lines = part.split("\n")
                    for i, line in enumerate(lines):
                        if "ALGORITHM" in line:
                            algorithm = "\n".join(lines[i+1:]).strip()
                            if algorithm:
                                logger.info(f"Generated algorithm (iteration {iteration})")
                                return algorithm
        
        return response


class LocalCodeAgent(CodeAgent):
    """Code agent with local validation."""
    
    def generate_code(self, algorithm_description: str, iteration: int) -> str:
        """
        Generate and validate code locally.
        
        Args:
            algorithm_description: algorithm description
            iteration: iteration number
        
        Returns:
            Valid Python code
        """
        from prompts import prompt_loader
        from validators import CodeValidator
        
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
                "content": f"{prompt}\n\nGeneration #{iteration}. Ensure code is bug-free.",
            }
        ]
        
        response = self.client.call(messages, temperature=0.2, max_tokens=2000)
        
        # Extract code
        code = self._extract_code(response)
        
        # Validate
        validation = CodeValidator.validate_all(code)
        if not validation["is_valid"]:
            logger.warning(f"Code validation failed: {validation}")
            # Request fix
            return self._request_code_fix(algorithm_description, code, validation)
        
        logger.info(f"Code generated and validated (iteration {iteration})")
        return code
    
    def _extract_code(self, response: str) -> str:
        """Extract code from response."""
        if "```python" in response:
            parts = response.split("```python")
            if len(parts) > 1:
                return parts[1].split("```")[0].strip()
        elif "```" in response:
            parts = response.split("```")
            if len(parts) > 1:
                code = parts[1].strip()
                if code.startswith("python"):
                    code = code[6:].strip()
                return code
        
        return response
    
    def _request_code_fix(self, algorithm: str, code: str, validation: dict) -> str:
        """Request code fix from agent."""
        logger.info("Requesting code fix...")
        
        error_msg = validation.get("syntax_error") or validation.get("function_error") or "Unknown error"
        
        messages = [
            {
                "role": "system",
                "content": "You are a Python code debugger. Fix the code errors.",
            },
            {
                "role": "user",
                "content": f"Fix this code error:\n{error_msg}\n\nCode:\n```python\n{code}\n```",
            }
        ]
        
        response = self.client.call(messages, temperature=0.2, max_tokens=2000)
        
        return self._extract_code(response)
