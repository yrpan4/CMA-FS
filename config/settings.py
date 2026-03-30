"""Configuration management for TSP Heuristic Generator."""
import os
from pathlib import Path
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Application settings loaded from .env file."""
    
    # Agent Backend Configuration
    # Backend type: "api", "gpu", "llama_cpp"
    algorithm_agent_backend: str = Field(default="api")
    code_agent_backend: str = Field(default="llama_cpp")
    
    # Model Loading Mode: "lazy" (load on demand) or "persistent" (load at start)
    model_loading_mode: str = Field(default="persistent")
    
    # API Configuration (used when backend is "api")
    algorithm_agent_api_url: str = Field(default="")
    algorithm_agent_api_key: str = Field(default="")
    algorithm_agent_model: str = Field(default="gpt-4o-mini")
    
    code_agent_api_url: str = Field(default="")
    code_agent_api_key: str = Field(default="")
    code_agent_model: str = Field(default="gpt-4o-mini")
    
    # llama.cpp Configuration (used when backend is "llama_cpp")
    code_agent_model_path: str = Field(default="./models/qwen2.5-coder-7b-instruct-q4_k_m.gguf")
    code_agent_n_gpu_layers: int = Field(default=40)
    code_agent_n_ctx: int = Field(default=2048)
    
    # GPU Configuration (for future GPU backend)
    use_cuda: bool = Field(default=True)
    device: str = Field(default="cuda")
    
    # TSP Configuration
    tsp_test_file: str = Field(default="dataset/TSPLIB/eil51.tsp")
    tsp_best_solution: int = Field(default=426)
    
    # Project Configuration
    log_level: str = Field(default="INFO")
    duplicate_threshold: float = Field(default=0.8)
    
    # Paths
    project_root: Path = Field(default_factory=lambda: Path(__file__).parent.parent)
    logs_dir: Path = Field(default_factory=lambda: Path(__file__).parent.parent / "logs")
    memory_dir: Path = Field(default_factory=lambda: Path(__file__).parent.parent / "memory")
    prompts_dir: Path = Field(default_factory=lambda: Path(__file__).parent.parent / "prompts" / "templates")
    models_dir: Path = Field(default_factory=lambda: Path(__file__).parent.parent / "models")
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False
        extra = "ignore"  # Allow extra fields from .env
    
    def __init__(self, **data):
        super().__init__(**data)
        # Create necessary directories
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        (self.memory_dir / "generated_algorithms").mkdir(parents=True, exist_ok=True)
        (self.memory_dir / "generated_codes").mkdir(parents=True, exist_ok=True)


# Global settings instance
settings = Settings()
