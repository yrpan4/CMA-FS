"""Abstract LLM client interface supporting multiple backends (API, GPU, llama.cpp)."""
from abc import ABC, abstractmethod
from typing import Optional, Dict, Any
from enum import Enum
from logger import logger


class BackendType(Enum):
    """Supported LLM backend types."""
    API = "api"
    GPU = "gpu"
    LLAMA_CPP = "llama_cpp"


class ModelLoadingMode(Enum):
    """Model lifecycle management modes."""
    LAZY = "lazy"  # Load on demand, release after use
    PERSISTENT = "persistent"  # Load at start, release at end


class AbstractLLMClient(ABC):
    """Abstract base class for LLM clients supporting multiple backends."""
    
    def __init__(self, 
                 backend_type: BackendType,
                 model: str,
                 agent_type: str = "unknown",
                 loading_mode: ModelLoadingMode = ModelLoadingMode.LAZY):
        """
        Initialize LLM client.
        
        Args:
            backend_type: Type of backend to use
            model: Model name/path
            agent_type: Type of agent (algorithm_agent, code_agent, etc.)
            loading_mode: How to manage model lifecycle
        """
        self.backend_type = backend_type
        self.model = model
        self.agent_type = agent_type
        self.loading_mode = loading_mode
        self.is_loaded = False
    
    @abstractmethod
    def call(self, 
             messages: list[dict], 
             temperature: float = 0.7, 
             max_tokens: int = 2000) -> str:
        """
        Call LLM with messages.
        
        Args:
            messages: List of message dicts with 'role' and 'content'
            temperature: Sampling temperature
            max_tokens: Maximum tokens in response
        
        Returns:
            Response text from the model
        """
        pass
    
    @abstractmethod
    def load_model(self) -> None:
        """Load model into memory."""
        pass
    
    @abstractmethod
    def unload_model(self) -> None:
        """Unload model from memory."""
        pass
    
    def ensure_loaded(self) -> None:
        """Ensure model is loaded, loading if necessary."""
        if not self.is_loaded:
            self.load_model()
    
    def maybe_unload(self) -> None:
        """Unload model if in lazy loading mode."""
        if self.loading_mode == ModelLoadingMode.LAZY:
            self.unload_model()
    
    def __enter__(self):
        """Context manager entry."""
        self.ensure_loaded()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.maybe_unload()


class APILLMClient(AbstractLLMClient):
    """LLM client for HTTP API backends."""
    
    def __init__(self, 
                 api_url: str,
                 api_key: str,
                 model: str,
                 agent_type: str = "unknown",
                 loading_mode: ModelLoadingMode = ModelLoadingMode.PERSISTENT):
        """
        Initialize API LLM client.
        
        Args:
            api_url: API endpoint URL
            api_key: API authentication key
            model: Model name
            agent_type: Type of agent
            loading_mode: Model loading strategy
        """
        super().__init__(BackendType.API, model, agent_type, loading_mode)
        self.api_url = api_url
        self.api_key = api_key
        self.base_url = f"https://{api_url}/v1"
        self.is_loaded = True  # API clients don't need explicit loading
    
    def load_model(self) -> None:
        """API clients don't need explicit loading."""
        self.is_loaded = True
        logger.info(f"API client ready: {self.model}")
    
    def unload_model(self) -> None:
        """API clients don't hold model in memory."""
        self.is_loaded = False
    
    def call(self, 
             messages: list[dict], 
             temperature: float = 0.7, 
             max_tokens: int = 2000) -> str:
        """
        Call API LLM.
        
        Args:
            messages: List of message dicts
            temperature: Sampling temperature
            max_tokens: Maximum tokens in response
        
        Returns:
            Response text from the model
        """
        import requests
        import json
        
        self.ensure_loaded()
        
        try:
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            }
            
            payload = {
                "model": self.model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            
            logger.info(f"Calling {self.model} via API {self.api_url}")
            response = requests.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=payload,
                timeout=30
            )
            response.raise_for_status()
            
            result = response.json()
            content = result["choices"][0]["message"]["content"]
            
            logger.info(f"Received response ({len(content)} chars)")
            return content
        
        except requests.exceptions.RequestException as e:
            logger.error(f"API call failed: {e}")
            raise
        finally:
            self.maybe_unload()


class LlamaCppClient(AbstractLLMClient):
    """LLM client for llama.cpp backend with local model support."""
    
    def __init__(self,
                 model_path: str,
                 n_gpu_layers: int = 40,
                 n_ctx: int = 2048,
                 agent_type: str = "unknown",
                 loading_mode: ModelLoadingMode = ModelLoadingMode.LAZY):
        """
        Initialize llama.cpp client.
        
        Args:
            model_path: Path to GGUF model file
            n_gpu_layers: Number of layers to offload to GPU
            n_ctx: Context window size
            agent_type: Type of agent
            loading_mode: Model lifecycle management (LAZY or PERSISTENT)
        """
        from pathlib import Path
        
        model_name = Path(model_path).stem
        super().__init__(BackendType.LLAMA_CPP, model_name, agent_type, loading_mode)
        self.model_path = model_path
        self.n_gpu_layers = n_gpu_layers
        self.n_ctx = n_ctx
        self.llm = None  # Will hold the llama.cpp instance
        self._import_mode = "auto"  # Can be "llama_cpp_python" or "ollama"
    
    def load_model(self) -> None:
        """Load GGUF model into memory using llama-cpp-python or ollama."""
        if self.is_loaded and self.llm is not None:
            logger.info(f"Model {self.model} already loaded")
            return
        
        # Try llama-cpp-python first
        if self._try_load_with_llama_cpp_python():
            return
        
        # Fallback to ollama
        if self._try_load_with_ollama():
            return
        
        # If both fail, raise error
        logger.error("Could not load model with any backend")
        raise RuntimeError("Failed to load model: llama-cpp-python and ollama not available")
    
    def _try_load_with_llama_cpp_python(self) -> bool:
        """Try to load model using LlamaIndex with llama-cpp-python."""
        try:
            from pathlib import Path
            from llama_index.llms.llama_cpp import LlamaCPP

            model_path = str(Path(self.model_path).resolve())
            if not Path(model_path).exists():
                logger.error(f"GGUF model file not found: {model_path}")
                return False

            logger.info(f"Loading model {model_path} with LlamaIndex LlamaCPP...")

            self.llm = LlamaCPP(
                model_path=model_path,
                context_window=self.n_ctx,
                max_new_tokens=2048,
                temperature=0.7,
                model_kwargs={"n_gpu_layers": self.n_gpu_layers},
                verbose=False,
            )

            self.is_loaded = True
            self._import_mode = "llama_index"
            logger.info(f"Model {self.model} loaded successfully with LlamaIndex LlamaCPP")
            return True

        except ImportError as e:
            logger.debug(f"LlamaIndex not available: {e}")
            return False
        except Exception as e:
            logger.error(f"Failed to load with LlamaIndex: {e}")
            return False
    
    def _try_load_with_ollama(self) -> bool:
        """Try to load model using ollama."""
        try:
            import subprocess
            import json
            from pathlib import Path
            
            model_path = str(Path(self.model_path).absolute())
            
            logger.info(f"Loading model {model_path} with ollama...")
            
            # Check if ollama is available
            try:
                subprocess.run(["ollama", "--version"], capture_output=True, check=True, timeout=5)
            except:
                logger.debug("ollama not available")
                return False
            
            # Create a modelfile for ollama
            modelfile_content = f"FROM {model_path}"
            
            # Create temporary modelfile
            import tempfile
            with tempfile.NamedTemporaryFile(mode='w', suffix='.Modelfile', delete=False) as f:
                f.write(modelfile_content)
                modelfile_path = f.name
            
            try:
                # Try to create the model
                subprocess.run(
                    ["ollama", "create", "tsp-coder", "-f", modelfile_path],
                    capture_output=True,
                    timeout=30
                )
                
                # Store ollama details
                self.llm = {"type": "ollama", "model": "tsp-coder"}
                self.is_loaded = True
                self._import_mode = "ollama"
                logger.info(f"Model loaded successfully with ollama")
                return True
            finally:
                import os
                try:
                    os.unlink(modelfile_path)
                except:
                    pass
        
        except Exception as e:
            logger.debug(f"Failed to load with ollama: {e}")
            return False
    
    def unload_model(self) -> None:
        """Unload model from memory."""
        if self.llm is not None:
            try:
                if self._import_mode == "llama_index":
                    # LlamaIndex models don't have explicit unload, just release reference
                    del self.llm
                elif self._import_mode == "llama_cpp_python":
                    del self.llm
                elif self._import_mode == "ollama":
                    # Ollama models stay loaded in memory
                    pass
                
                self.llm = None
                self.is_loaded = False
                logger.info(f"Model {self.model} unloaded")
            except Exception as e:
                logger.warning(f"Error unloading model: {e}")
    
    def call(self, 
             messages: list[dict], 
             temperature: float = 0.7, 
             max_tokens: int = 2000) -> str:
        """
        Call llama.cpp model.
        
        Args:
            messages: List of message dicts with 'role' and 'content'
            temperature: Sampling temperature
            max_tokens: Maximum tokens in response
        
        Returns:
            Response text from the model
        """
        self.ensure_loaded()
        
        try:
            if self._import_mode == "llama_index":
                return self._call_with_llama_index(messages, temperature, max_tokens)
            elif self._import_mode == "llama_cpp_python":
                return self._call_with_llama_cpp_python(messages, temperature, max_tokens)
            elif self._import_mode == "ollama":
                return self._call_with_ollama(messages, temperature, max_tokens)
            else:
                raise RuntimeError("No backend loaded")
        
        finally:
            self.maybe_unload()
    
    def _call_with_llama_index(self, messages: list[dict], temperature: float, max_tokens: int) -> str:
        """Call using LlamaIndex with LlamaCPP."""
        logger.info(f"Calling LlamaIndex LlamaCPP model {self.model}...")

        try:
            response = self.llm.complete(
                self._format_messages_to_prompt(messages),
                temperature=temperature,
                max_new_tokens=max_tokens,
            )

            content = response.text.strip() if hasattr(response, "text") else str(response).strip()
            logger.info(f"Received response ({len(content)} chars)")
            return content

        except Exception as e:
            logger.error(f"LlamaIndex LlamaCPP call failed: {e}")
            raise
    
    def _call_with_llama_cpp_python(self, messages: list[dict], temperature: float, max_tokens: int) -> str:
        """Call using llama-cpp-python."""
        # Convert messages to prompt format
        prompt_text = self._format_messages_to_prompt(messages)
        
        logger.info(f"Calling llama.cpp model {self.model}...")
        response = self.llm(
            prompt_text,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=0.95,
        )
        
        content = response["choices"][0]["text"].strip()
        logger.info(f"Received response ({len(content)} chars)")
        return content
    
    def _call_with_ollama(self, messages: list[dict], temperature: float, max_tokens: int) -> str:
        """Call using ollama."""
        import subprocess
        import json
        
        # Format prompt
        prompt_text = self._format_messages_to_prompt(messages)
        
        logger.info(f"Calling ollama model {self.llm['model']}...")
        
        try:
            response = subprocess.run(
                [
                    "ollama", "run",
                    self.llm["model"],
                    prompt_text
                ],
                capture_output=True,
                text=True,
                timeout=300
            )
            
            if response.returncode != 0:
                logger.error(f"Ollama error: {response.stderr}")
                raise RuntimeError(f"Ollama call failed: {response.stderr}")
            
            content = response.stdout.strip()
            logger.info(f"Received response ({len(content)} chars)")
            return content
        
        except subprocess.TimeoutExpired:
            logger.error("Ollama call timed out")
            raise RuntimeError("Ollama call timed out")
    
    @staticmethod
    def _format_messages_to_prompt(messages: list[dict]) -> str:
        """
        Convert messages to prompt format for llama.cpp.
        
        Args:
            messages: List of message dicts
        
        Returns:
            Formatted prompt string
        """
        prompt = ""
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            
            if role == "system":
                prompt += f"System: {content}\n\n"
            elif role == "user":
                prompt += f"User: {content}\n\n"
            elif role == "assistant":
                prompt += f"Assistant: {content}\n\n"
        
        prompt += "Assistant:"
        return prompt


class ClientFactory:
    """Factory for creating LLM clients based on backend type."""
    
    @staticmethod
    def create_client(backend_type: BackendType,
                     config: Dict[str, Any],
                     agent_type: str = "unknown",
                     loading_mode: ModelLoadingMode = ModelLoadingMode.LAZY) -> AbstractLLMClient:
        """
        Create appropriate LLM client based on backend type.
        
        Args:
            backend_type: Type of backend to use
            config: Configuration dict for the backend
            agent_type: Type of agent
            loading_mode: Model lifecycle management mode
        
        Returns:
            Configured LLM client instance
        
        Raises:
            ValueError: If backend type is unsupported
        """
        if backend_type == BackendType.API:
            return APILLMClient(
                api_url=config.get("api_url"),
                api_key=config.get("api_key"),
                model=config.get("model"),
                agent_type=agent_type,
                loading_mode=loading_mode
            )
        
        elif backend_type == BackendType.LLAMA_CPP:
            return LlamaCppClient(
                model_path=config.get("model_path"),
                n_gpu_layers=config.get("n_gpu_layers", 40),
                n_ctx=config.get("n_ctx", 2048),
                agent_type=agent_type,
                loading_mode=loading_mode
            )
        
        else:
            raise ValueError(f"Unsupported backend type: {backend_type}")

