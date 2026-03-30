"""Prompt loader and template management."""
from pathlib import Path
from typing import Dict, Any
from logger import logger
from config import settings


class PromptLoader:
    """Load and manage prompt templates."""
    
    def __init__(self):
        self.prompts_dir = settings.prompts_dir
    
    def load_prompt(self, prompt_name: str) -> str:
        """Load a prompt template by name."""
        try:
            from prompts.templates.prompts import (
                ALGORITHM_AGENT_PROMPT,
                CODE_AGENT_SYSTEM_PROMPT,
                CODE_AGENT_PROMPT_TEMPLATE,
                TEST_AGENT_PROMPT_TEMPLATE,
                SYNTHESIS_AGENT_PROMPT,
            )
            
            prompts = {
                "algorithm_agent": ALGORITHM_AGENT_PROMPT,
                "code_agent_system": CODE_AGENT_SYSTEM_PROMPT,
                "code_agent": CODE_AGENT_PROMPT_TEMPLATE,
                "test_agent": TEST_AGENT_PROMPT_TEMPLATE,
                "synthesis_agent": SYNTHESIS_AGENT_PROMPT,
            }
            
            if prompt_name in prompts:
                logger.info(f"Loaded prompt: {prompt_name}")
                return prompts[prompt_name]
            else:
                raise ValueError(f"Unknown prompt: {prompt_name}")
        
        except ImportError as e:
            logger.error(f"Failed to load prompt templates: {e}")
            raise
    
    def render_prompt(self, prompt_template: str, **kwargs) -> str:
        """Render a prompt template with variables."""
        try:
            rendered = prompt_template.format(**kwargs)
            logger.info(f"Prompt rendered with {len(kwargs)} variables")
            return rendered
        except KeyError as e:
            logger.error(f"Missing template variable: {e}")
            raise


# Global loader instance
prompt_loader = PromptLoader()
