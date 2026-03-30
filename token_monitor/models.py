"""Data models for token monitoring."""
from dataclasses import dataclass, asdict, field
from datetime import datetime
from typing import Optional, Dict, Any
import json


@dataclass
class TokenUsage:
    """Token usage statistics."""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    
    def __post_init__(self):
        """Ensure total tokens is calculated."""
        if self.total_tokens == 0:
            self.total_tokens = self.prompt_tokens + self.completion_tokens
    
    def to_dict(self) -> Dict[str, int]:
        """Convert to dictionary."""
        return asdict(self)


@dataclass
class APICallRecord:
    """Record of a single API call."""
    timestamp: str
    agent_type: str  # 'algorithm_agent' or 'code_agent'
    model: str
    api_url: str
    iteration: int
    temperature: float
    max_tokens: int
    
    # Token usage
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    
    # Response info
    response_length: int = 0  # Length of response text
    response_preview: str = ""  # First 100 chars of response
    
    # Status
    success: bool = True
    error_message: Optional[str] = None
    
    # Cost estimation (in USD, approximate)
    estimated_cost: float = 0.0
    
    # Additional metadata
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        """Calculate total tokens and estimated cost."""
        self.total_tokens = self.prompt_tokens + self.completion_tokens
        self._calculate_cost()
    
    def _calculate_cost(self):
        """Calculate estimated cost based on model pricing.
        
        Approximate pricing (as of 2024):
        - gpt-4o-mini: $0.15/1M input tokens, $0.60/1M output tokens
        - gpt-4: $0.03/1K input tokens, $0.06/1K output tokens
        - gpt-3.5-turbo: $0.50/1M input tokens, $1.50/1M output tokens
        """
        if "gpt-4o-mini" in self.model.lower():
            input_cost = self.prompt_tokens * 0.15 / 1000000
            output_cost = self.completion_tokens * 0.60 / 1000000
        elif "gpt-4" in self.model.lower() and "gpt-4o" not in self.model.lower():
            input_cost = self.prompt_tokens * 0.03 / 1000
            output_cost = self.completion_tokens * 0.06 / 1000
        elif "gpt-3.5" in self.model.lower():
            input_cost = self.prompt_tokens * 0.50 / 1000000
            output_cost = self.completion_tokens * 1.50 / 1000000
        else:
            # Default fallback
            input_cost = self.prompt_tokens * 0.15 / 1000000
            output_cost = self.completion_tokens * 0.60 / 1000000
        
        self.estimated_cost = input_cost + output_cost
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)
    
    def to_json_str(self) -> str:
        """Convert to JSON string."""
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False)


@dataclass
class SessionTokenStats:
    """Aggregated token statistics for a session."""
    session_start_time: str
    session_end_time: Optional[str] = None
    total_api_calls: int = 0
    successful_calls: int = 0
    failed_calls: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_tokens: int = 0
    total_cost: float = 0.0
    calls_by_agent: Dict[str, int] = field(default_factory=dict)
    calls_by_model: Dict[str, int] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    
    def add_record(self, record: APICallRecord):
        """Add an API call record to stats."""
        self.total_api_calls += 1
        if record.success:
            self.successful_calls += 1
        else:
            self.failed_calls += 1
            if record.error_message:
                self.errors.append(f"{record.timestamp}: {record.error_message}")
        
        self.total_prompt_tokens += record.prompt_tokens
        self.total_completion_tokens += record.completion_tokens
        self.total_tokens += record.total_tokens
        self.total_cost += record.estimated_cost
        
        # Track by agent
        if record.agent_type not in self.calls_by_agent:
            self.calls_by_agent[record.agent_type] = 0
        self.calls_by_agent[record.agent_type] += 1
        
        # Track by model
        if record.model not in self.calls_by_model:
            self.calls_by_model[record.model] = 0
        self.calls_by_model[record.model] += 1
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)
    
    def to_json_str(self) -> str:
        """Convert to JSON string."""
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False, default=str)
