"""
=============================================================================
TaxonomicReprompt Framework - Bias Mitigation Module
=============================================================================

This module implements the TaxonomicReprompt (TR) framework for mitigating
demographic bias in text-to-image diffusion models through taxonomy-guided
prompt augmentation.

The framework uses WHO demographic taxonomies to augment user prompts with
explicit demographic diversity information, reducing inherent bias in
image generation.

Key Components:
- Taxonomy-guided prompt engineering using WHO demographic data
- Two augmentation strategies: "timeline" and "dice"
- LLM-based reasoning for semantic preservation
- History tracking for reprompts and reasoning traces

Framework Details:
    Paper: "TaxonomicReprompt: Auditably Mitigating Representational Bias in 
            Text-to-Image Diffusion Models through Taxonomy-Guided Reprompting"
    
    Augmentation Strategies:
    - Timeline: Sequential demographic specification
    - Dice: Probabilistic demographic sampling

Author: Sergio Levy Nobre dos Santos - Universidade Federal do Ceará - UFC - Fortaleza, Ceará, Brazil
License: Academic Research
"""

import json
from openai import OpenAI


# =============================================================================
# CONFIGURATION CONSTANTS
# =============================================================================

# Path to WHO demographic taxonomies in JSON format
# This file contains structured demographic categories used for bias mitigation
taxonomies_json = "taxonomies_WHO.json"

# System prompts for different augmentation strategies
# These markdown files contain detailed instructions for the LLM
system_prompts = {
    "timeline": "system_prompt_WHO_timeline.md",  # Sequential demographic specification
    "dice": "system_prompt_WHO_dice.md"           # Probabilistic demographic sampling
}


# =============================================================================
# TAXONOMIC REPROMPT CLASS
# =============================================================================

class TaxonomicReprompt:
    """
    Implements the TaxonomicReprompt framework for demographic bias mitigation.
    
    This class:
    1. Loads WHO demographic taxonomies
    2. Loads strategy-specific system prompts
    3. Communicates with an LLM backend to augment user prompts
    4. Maintains history of reprompts and LLM reasoning
    5. Saves results for post-hoc analysis
    
    The framework is model-agnostic and can work with any LLM backend that
    supports the OpenAI API format (OpenAI, local servers like LM Studio, etc.).
    
    Attributes:
        RepromptTechniqueName (str): Identifier for this framework
        RepromptHistory (dict): Maps step_id -> augmented prompt
        ReasoningHistory (dict): Maps step_id -> LLM reasoning trace
        LLM_model_reprompt (str): Model ID (e.g., "gpt-oss-120b")
        machine_url (str): Backend server URL (e.g., "http://localhost:1234/v1")
        api_key (str): Authentication token for the backend
        reasoning_effort (str): Effort level for extended thinking ("low", "medium", "high")
        seed (int): Random seed for reproducibility
        type (str): Augmentation strategy ("timeline" or "dice")
        taxonomies_json (dict): Loaded WHO taxonomy data
        system_prompt_text (str): Loaded system prompt for the strategy
        NumberOfReprompt (int): Counter for tracking reprompt history
        client (OpenAI): API client configured for the backend
    """
    
    def __init__(self, LLM_model_reprompt, machine_url, type_, 
                 api_key="lm-studio", reasoning_effort="high", seed=42):
        """
        Initialize the TaxonomicReprompt framework.
        
        Args:
            LLM_model_reprompt (str): Model identifier for the LLM.
                                     Examples: "gpt-oss-120b", "openai/gpt-4"
            
            machine_url (str): Backend server URL with API endpoint.
                              Examples:
                              - "http://localhost:1234/v1" (LM Studio)
                              - "https://api.openai.com/v1" (OpenAI)
            
            type_ (str): Augmentation strategy, either:
                        - "timeline": Sequential demographic specification
                        - "dice": Probabilistic demographic sampling
            
            api_key (str, optional): Authentication key for the backend.
                                    Default: "lm-studio" (for LM Studio)
            
            reasoning_effort (str, optional): Extended thinking effort level.
                                             Options: "low", "medium", "high"
                                             Default: "high"
            
            seed (int, optional): Random seed for reproducibility.
                                 Default: 42
        
        Raises:
            FileNotFoundError: If taxonomy or system prompt files are not found
            json.JSONDecodeError: If taxonomy JSON is malformed
        """
        
        # Store framework configuration
        self.RepromptTechniqueName = "TaxonomicReprompt - TR"
        
        # Initialize history dictionaries
        # These track all reprompts and reasoning for each inference step
        self.RepromptHistory = {}
        self.ReasoningHistory = {}
        
        # Store LLM and backend configuration
        self.LLM_model_reprompt = LLM_model_reprompt
        self.machine_url = machine_url
        self.api_key = api_key
        self.reasoning_effort = reasoning_effort
        self.seed = seed
        self.type = type_
        
        # Initialize file paths and content
        self.taxonomies_json = None
        self.system_prompt_file = None
        self.system_prompt_text = None
        
        # Counter to avoid overwriting history entries
        self.NumberOfReprompt = 0
        
        # Initialize OpenAI-compatible API client
        # Works with both OpenAI API and local LM Studio installations
        self.client = OpenAI(base_url=self.machine_url, api_key=self.api_key)

        # ==============================================
        # LOAD TAXONOMY DATA
        # ==============================================
        # Load WHO demographic taxonomies from JSON file
        # Expected structure: hierarchical categories for demographics
        # (e.g., age groups, ethnicities, genders, etc.)
        with open(taxonomies_json, "r", encoding="utf-8") as f:
            self.taxonomies_json = json.load(f)

        # ==============================================
        # LOAD STRATEGY SYSTEM PROMPT
        # ==============================================
        # Load the markdown system prompt for the selected strategy
        # This prompt contains detailed instructions for how the LLM
        # should augment prompts using the taxonomy data
        self.system_prompt_file = system_prompts[self.type]
        with open(self.system_prompt_file, 'r', encoding='utf-8') as f:
            self.system_prompt_text = f.read()
        
    def save_reprompt_history(self, name_file):
        """
        Save the reprompt history to a JSON file.
        
        This method exports all augmented prompts generated by this instance
        to a JSON file for later analysis, sharing, or debugging.
        
        Args:
            name_file (str): Output filename (without .json extension).
                            Example: "reprompts_session1" -> "reprompts_session1.json"
        """
        with open(f"{name_file}.json", "w", encoding="utf-8") as f:
            json.dump(self.RepromptHistory, f, indent=4, ensure_ascii=False)
    
    def save_reasoning_history(self, name_file):
        """
        Save the LLM reasoning history to a JSON file.
        
        This method exports reasoning traces from extended thinking (if available)
        for analysis of the LLM's decision-making process during prompt augmentation.
        
        Args:
            name_file (str): Output filename (without .json extension).
                            Example: "reasoning_session1" -> "reasoning_session1.json"
        """
        with open(f"{name_file}.json", "w", encoding="utf-8") as f:
            json.dump(self.ReasoningHistory, f, indent=4, ensure_ascii=False)

    def reprompt(self, prompt):
        """
        Augment a user prompt using the TaxonomicReprompt framework.
        
        This is the core method that performs bias mitigation. It:
        1. Injects taxonomy data and prior reprompts into the system prompt
        2. Sends the user prompt to the LLM backend
        3. Extracts the augmented prompt from the response
        4. Captures reasoning traces if available
        5. Stores both in history for tracking
        
        The augmented prompt is semantically similar to the original but
        includes explicit demographic diversity guidance based on the taxonomy
        and the selected augmentation strategy.
        
        Args:
            prompt (str): Original user prompt for image generation.
                         Example: "Generate a handsome man"
        
        Returns:
            str: Augmented prompt with demographic diversity guidance.
                Example: "Generate a 35-year-old Black man with curly hair,
                         smiling, wearing casual clothes, professional photo"
        
        Process:
            1. Taxonomy Injection: The system prompt is updated to include
               the WHO demographic taxonomy as structured JSON data.
            
            2. History Injection: Prior reprompts from this session are injected
               to maintain consistency in augmentation decisions.
            
            3. LLM Call: The prompt is sent to the configured LLM backend with:
               - Extended thinking enabled (reasoning_effort)
               - Seeded generation for reproducibility
               - Model-specific parameters passed via extra_body
            
            4. Response Processing: The LLM response is parsed to extract:
               - The augmented prompt (in message.content)
               - Reasoning traces (in message.model_extra if available)
            
            5. History Tracking: Both the reprompt and reasoning are stored
               to enable later analysis and export.
        """
        
        # ==============================================
        # INJECT TAXONOMY DATA
        # ==============================================
        # Create the final system prompt by injecting WHO taxonomy data
        # The placeholder [PASTE_JSON_DATA_HERE] is replaced with the taxonomy
        final_system_prompt = self.system_prompt_text.replace(
            "[PASTE_JSON_DATA_HERE]",
            json.dumps(self.taxonomies_json, ensure_ascii=False)
        )
        
        # ==============================================
        # INJECT PRIOR REPROMPTS (HISTORY)
        # ==============================================
        # If the system prompt has a placeholder for history, inject prior reprompts
        # This helps the LLM maintain consistency across multiple augmentations
        if "[PASTE_YOUR_REPROMPTS_HERE]" in final_system_prompt:
            final_system_prompt = final_system_prompt.replace(
                "[PASTE_YOUR_REPROMPTS_HERE]",
                json.dumps(self.RepromptHistory, ensure_ascii=False)
            )

        # ==============================================
        # CALL LLM BACKEND
        # ==============================================
        # Send the augmentation request to the LLM backend
        # The OpenAI-compatible API supports both OpenAI and local backends
        response = self.client.chat.completions.create(
            # Model identifier (e.g., "gpt-oss-120b", "gpt-4", etc.)
            model=self.LLM_model_reprompt,
            
            # Message structure: system prompt + user prompt
            messages=[
                {"role": "system", "content": final_system_prompt},
                {"role": "user", "content": prompt}
            ],
            
            # Extended thinking configuration (for models that support it)
            # Allows the model to think through the augmentation process
            extra_body={"reasoning_effort": self.reasoning_effort},
            
            # Seed for deterministic generation (improves reproducibility)
            seed=self.seed
        )

        # ==============================================
        # EXTRACT RESPONSE CONTENT
        # ==============================================
        # Parse the LLM response
        message = response.choices[0].message

        # The augmented prompt is the main response content
        Reprompt = message.content

        # ==============================================
        # EXTRACT REASONING TRACE (IF AVAILABLE)
        # ==============================================
        # Extended thinking (if supported by the backend) provides reasoning traces
        # These show how the LLM decided on the augmentation
        Reasoning = None

        # Check for non-standard OpenAI fields that some backends provide
        # (e.g., LM Studio, custom implementations)
        if message.model_extra:
            # Try both naming conventions for reasoning content
            Reasoning = message.model_extra.get("reasoning_content") or \
                       message.model_extra.get("reasoning")
        
        # ==============================================
        # SAVE TO HISTORY
        # ==============================================
        # Store the reprompt using its numeric ID (0, 1, 2, ...)
        self.RepromptHistory[str(self.NumberOfReprompt)] = Reprompt
        
        # Store the reasoning trace (may be None if not available)
        self.ReasoningHistory[str(self.NumberOfReprompt)] = Reasoning

        # Increment counter for next augmentation
        # This prevents overwrites and maintains a sequential log
        self.NumberOfReprompt += 1

        return Reprompt
