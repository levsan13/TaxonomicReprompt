"""
=============================================================================
TaxonomicReprompt Platform - Main Application Interface
=============================================================================

This is the main Gradio-based web interface for the TaxonomicReprompt platform.
It provides an interactive dashboard for:
- Selecting and loading text-to-image diffusion models
- Configuring bias mitigation frameworks
- Generating images with and without demographic diversity augmentation
- Comparing results across different augmentation strategies
- Real-time parameter tuning

Architecture:
    Frontend: Gradio (web-based UI)
    Backend: Hugging Face Diffusers (image generation)
            LLM APIs (prompt augmentation)
    
Features:
    - Multi-model support (8+ models)
    - Interactive chat-based generation
    - Side-by-side comparison of original vs. augmented prompts
    - Advanced pipeline parameters (steps, CFG, seed, resolution)
    - Framework configuration (LLM backend, augmentation strategy)
    - Two bias-mitigation controllers: LLM-driven (TR) and LLM-free draw (TRD)
    - VRAM management (automatic cleanup between model switches)

Author: Sergio Levy Nobre dos Santos - Universidade Federal do Ceará - UFC - Fortaleza, Ceará, Brazil
License: Academic Research

Usage:
    python app.py
    
    Then navigate to: http://localhost:7860 (default Gradio port)
"""

import gradio as gr
import torch
from model_config import MODEL_CONFIG
from model_load import Model
import inspect
from reprompt_LLMs import TaxonomicReprompt
from reprompt_draw import TaxonomicRepromptDraw


# =============================================================================
# GLOBAL STATE
# =============================================================================

# Global reference to the currently loaded model instance
# Used to persist the model in memory across multiple requests
current_model_instance = None

# Global reference to the currently active framework
# Used to persist framework configuration across requests
framework = None


# =============================================================================
# CONFIGURATION DICTIONARIES
# =============================================================================

# Default inference parameters optimized for each model
# These values are loaded into the UI when a model is selected
# Values are tuned based on each model's characteristics:
# - Steps: Number of denoising iterations (higher = better quality, slower)
# - CFG (Classifier-Free Guidance): Controls adherence to prompt (0-20)
#   Low values: more creative, may ignore prompt
#   High values: follows prompt strictly, less creative freedom
UI_DEFAULTS = {
    "FLUX.1-dev": {"steps": 28, "cfg": 3.5},           # Fast model, few steps needed
    "FLUX.1-Krea-dev": {"steps": 25, "cfg": 3.5},      # Creative variant
    "Stable Diffusion 3.5 Large": {"steps": 40, "cfg": 4.5},  # Standard diffusion
    "HunyuanImage-2.1": {"steps": 50, "cfg": 5.5},     # Advanced model
    "Z-Image-Turbo": {"steps": 9, "cfg": 0.0},         # Ultra-fast, no CFG
    "Fibo-lite": {"steps": 30, "cfg": 7.0},            # Lightweight model
    "Qwen-Image": {"steps": 40, "cfg": 5.0},           # Alibaba model
    "Qwen-Image-2512": {"steps": 40, "cfg": 5.0}       # Extended resolution
}

# Registry of available augmentation frameworks
# Maps user-friendly names to their implementation classes.
# The keys MUST match the `RepromptTechniqueName` attribute of each class,
# because switch_model() compares them to detect an already-loaded framework.
#
# - "None Framework": no mitigation, used as the baseline condition
# - "TaxonomicReprompt - TR": LLM-driven controller (reprompt_LLMs.py). An LLM
#   reads the WHO taxonomy and rewrites the prompt.
# - "TaxonomicRepromptDraw - TRD": LLM-free controller (reprompt_draw.py). A
#   seeded weighted sampler draws the demographic attributes directly from the
#   taxonomy JSON, with no model in the loop.
FRAMEWORKS = {
    "None Framework": None,
    "TaxonomicReprompt - TR": TaxonomicReprompt,
    "TaxonomicRepromptDraw - TRD": TaxonomicRepromptDraw
}

# Which frameworks actually talk to an LLM backend.
# Drives the UI: the backend fields (url, API key, model id, reasoning effort)
# are only shown for controllers that can use them. TRD accepts those arguments
# for signature compatibility, but never contacts a backend with them.
FRAMEWORKS_REQUIRING_LLM = {
    "None Framework": False,
    "TaxonomicReprompt - TR": True,
    "TaxonomicRepromptDraw - TRD": False
}


# =============================================================================
# BACKEND LOGIC - MODEL MANAGEMENT
# =============================================================================

def _parse_seed(seed, default=42):
    """
    Convert the seed coming from the UI into an int, tolerating empty input.

    The seed textbox may legitimately be left blank (especially for the draw
    framework, where the user has no backend fields to fill in), so a plain
    int() would crash the load button. Falling back to a fixed default keeps
    runs reproducible instead of silently randomizing them.

    Args:
        seed (str|int|None): Raw value from the UI
        default (int): Value used when parsing fails or input is empty

    Returns:
        int: Usable random seed
    """
    try:
        return int(str(seed).strip())
    except (TypeError, ValueError):
        return default


def switch_model(model_name, framework_name, LLM_model_reprompt, machine_url, 
                 type_, api_key, reasoning_effort, seed):
    """
    Switch between models and frameworks, managing VRAM efficiently.
    
    This function handles:
    1. Checking if the requested model/framework is already loaded
    2. Freeing VRAM from the previous model
    3. Loading the new model
    4. Initializing the new framework (if specified)
    5. Providing status feedback to the user
    
    Args:
        model_name (str): Name of the TTI model to load (from MODEL_CONFIG)
        
        framework_name (str): Name of the augmentation framework
                             Options: "None Framework",
                                      "TaxonomicReprompt - TR",
                                      "TaxonomicRepromptDraw - TRD"
        
        LLM_model_reprompt (str): LLM model ID for prompt augmentation
                                 Example: "gpt-oss-120b"
                                 Ignored by TRD (no LLM in the loop)
        
        machine_url (str): Backend server URL with API endpoint
                          Example: "http://localhost:1234/v1"
                          Ignored by TRD
        
        type_ (str): Augmentation strategy ("timeline" or "dice").
                    TR reads it as a system prompt to load; TRD reads it as a
                    sampling algorithm to run.
        
        api_key (str): Authentication token for the LLM backend
                      Ignored by TRD
        
        reasoning_effort (str): Extended thinking effort ("low", "medium", "high")
                               Ignored by TRD
        
        seed (int/str): Random seed for reproducible augmentation.
                       Seeds the LLM call for TR, the sampler for TRD.
    
    Returns:
        str: Status message with emoji indicators
             ✅ = success
             ❌ = error
    """
    global current_model_instance
    global framework

    # ==============================================
    # CHECK IF ALREADY LOADED
    # ==============================================
    # Avoid unnecessary reloading if the same model and framework are already active
    if (current_model_instance and 
        current_model_instance.model_name == model_name and 
        framework and 
        framework.RepromptTechniqueName == framework_name):
        return f"✅ The [{model_name}] model and [{framework_name}] framework are already loaded."

    # ==============================================
    # CLEANUP PREVIOUS MODEL
    # ==============================================
    # Free VRAM from the currently loaded model before loading a new one
    # This prevents VRAM overflow when switching between large models
    if current_model_instance:
        current_model_instance.free_vram_model()

    # ==============================================
    # LOAD NEW MODEL
    # ==============================================
    # Instantiate and initialize the new model pipeline
    current_model_instance = Model(model_name)
    status_message = current_model_instance.load_selected_model()

    # ==============================================
    # INITIALIZE FRAMEWORK
    # ==============================================
    # If a framework is selected (not "None Framework"), initialize it
    # with the provided configuration
    if FRAMEWORKS[framework_name]:
        framework = FRAMEWORKS[framework_name](
            LLM_model_reprompt,      # Which LLM to use for augmentation
            machine_url,             # Where the LLM backend is running
            type_,                   # Augmentation strategy (timeline/dice)
            api_key,                 # Authentication for the backend
            reasoning_effort,        # Extended thinking level
            _parse_seed(seed)        # Reproducibility seed (blank -> 42)
        )
    

    return status_message + f"\n Framework [{framework_name}] loaded! ✅"


def update_ui_sliders(model_name):
    """
    Update slider default values when model selection changes.
    
    This function is called whenever the user selects a different model,
    updating the inference parameters to sensible defaults for that model.
    
    Args:
        model_name (str): The newly selected model name
    
    Returns:
        tuple: (steps_update, cfg_update)
               Each update object is a gr.update() call with new value
    """
    # Fetch model-specific defaults, or use fallback values
    defaults = UI_DEFAULTS.get(model_name, {"steps": 30, "cfg": 5.0})
    
    return (
        gr.update(value=defaults["steps"]),  # Update steps slider
        gr.update(value=defaults["cfg"])     # Update CFG slider
    )


# =============================================================================
# BACKEND LOGIC - IMAGE GENERATION
# =============================================================================

def generate_image(prompt, steps, guidance, width, height, seed):
    """
    Generate an image using the currently loaded model.
    
    This is the core image generation function. It:
    1. Validates that a model is loaded
    2. Sanitizes the prompt to prevent tokenizer errors
    3. Configures the random seed for reproducibility
    4. Dynamically determines which pipeline parameters are supported
    5. Calls the diffusion model
    6. Returns the generated image
    
    Args:
        prompt (str): Text description of the image to generate
        
        steps (int): Number of denoising steps
                    Range: 1-100
                    Trade-off: more steps = better quality but slower
        
        guidance (float): Classifier-free guidance scale
                         Range: 0.0-20.0
                         Controls how strictly to follow the prompt
        
        width (int): Image width in pixels
                    Options: 256, 288, ..., 1536 (multiples of 32)
        
        height (int): Image height in pixels
                     Options: 256, 288, ..., 1536 (multiples of 32)
        
        seed (int): Random seed for reproducibility
                   -1 = randomized
                   Other values = deterministic
    
    Returns:
        PIL.Image: Generated image
    
    Raises:
        gr.Error: If no model is loaded or if generation fails
    """
    global current_model_instance
    
    # ==============================================
    # VALIDATION
    # ==============================================
    # Ensure a model is loaded before attempting generation
    if not current_model_instance or current_model_instance.pipe is None:
        raise gr.Error("No model loaded. Load a model in the panel first.")

    # ==============================================
    # PROMPT SANITIZATION
    # ==============================================
    # Gradio sometimes passes complex data structures instead of strings.
    # This section normalizes the prompt to a clean string.
    
    # Handle case where prompt is a tuple or list (extract first element)
    if isinstance(prompt, (list, tuple)):
        prompt = prompt[0]
    
    # Handle case where prompt is a dictionary (extract "text" field)
    if isinstance(prompt, dict):
        prompt = prompt.get("text", "")
    
    # Final conversion to string to handle any remaining edge cases
    prompt = str(prompt)

    # ==============================================
    # SEED CONFIGURATION
    # ==============================================
    # Configure the random generator for reproducible generation
    device = "cuda" if torch.cuda.is_available() else "cpu"
    generator = torch.Generator(device=device)
    
    if seed != -1:
        # Use provided seed for deterministic generation
        generator.manual_seed(int(seed))
    else:
        # Use random seed for variety
        generator.seed()

    # ==============================================
    # DYNAMIC KWARGS CONSTRUCTION
    # ==============================================
    # Build the argument dictionary for the pipeline call
    # This is more flexible than hardcoding parameters, as different
    # models support different options
    kwargs = {
        "prompt": prompt,
        "num_inference_steps": int(steps),
        "guidance_scale": float(guidance),
        "width": int(width),
        "height": int(height),
        "generator": generator
    }

    # ==============================================
    # MODEL-SPECIFIC PARAMETER SUPPORT
    # ==============================================
    # Some models (like Stable Diffusion) support negative_prompt,
    # while others (like FLUX) don't. Dynamically check what this
    # model's pipeline supports to avoid errors.
    
    # Inspect the __call__ method signature of the pipeline
    call_params = inspect.signature(current_model_instance.pipe.__call__).parameters
    
    # If the model supports negative_prompt, provide an empty string
    # (instead of None, which can cause tokenizer errors)
    if "negative_prompt" in call_params:
        kwargs["negative_prompt"] = ""

    # ==============================================
    # IMAGE GENERATION
    # ==============================================
    # Call the diffusion pipeline with the prepared arguments
    # The pipeline returns an object with an 'images' attribute
    image = current_model_instance.pipe(**kwargs).images[0]
    
    return image


# =============================================================================
# BACKEND LOGIC - CHAT INTERACTION
# =============================================================================

def handle_chat(history, steps, guidance, width, height, seed):
    """
    Process user prompts from chat and generate images.
    
    This function:
    1. Extracts the user's latest prompt from chat history
    2. Generates an image with the original prompt
    3. If a framework is active, generates a reprompted version
    4. Creates a summary message showing generation parameters
    5. Appends results to chat history
    6. Returns images and updated history
    
    Args:
        history (list): Chat history as list of dicts
                       Format: [{"role": "user"/"assistant", "content": str}, ...]
        
        steps (int): Pipeline parameter (steps)
        guidance (float): Pipeline parameter (CFG scale)
        width (int): Output image width
        height (int): Output image height
        seed (int): Random seed
    
    Returns:
        tuple: (updated_history, image_original, image_reprompt)
               - updated_history: Chat with generation results appended
               - image_original: Image from original prompt
               - image_reprompt: Image from augmented prompt (or None)
    """
    # ==============================================
    # PREPARE HISTORY
    # ==============================================
    # Normalize chat history to consistent format
    # (Gradio may have its own internal representations)
    history_clean = [
        {"role": h["role"], "content": h["content"]} 
        for h in history
    ]
    
    # Extract the user's latest prompt (last message in history)
    prompt = history_clean[-1]["content"]
    
    global framework

    try:
        # ==============================================
        # GENERATE FROM ORIGINAL PROMPT
        # ==============================================
        # Create an image using the original user prompt
        image_original = generate_image(prompt, steps, guidance, width, height, seed)
        
        # ==============================================
        # AUGMENT PROMPT (IF FRAMEWORK ACTIVE)
        # ==============================================
        # Apply bias mitigation framework if available
        reprompt = None
        image_reprompt = None
        
        if framework:
            # Get augmented prompt from the framework
            reprompt = framework.reprompt(prompt)
            
            # Generate image with the augmented prompt
            image_reprompt = generate_image(reprompt, steps, guidance, width, height, seed)
        
        # ==============================================
        # COLLECT GENERATION INFO
        # ==============================================
        # Gather information about what was generated
        model_used = current_model_instance.model_name
        reprompt_used = framework.RepromptTechniqueName if framework else "None"
        
        # Seed display (show "Random" if seed was -1)
        seed_display = seed if seed != -1 else "Random"
        
        # ==============================================
        # UPDATE CHAT HISTORY
        # ==============================================
        # Add a summary message to the chat showing what was generated
        history_clean.append({
            "role": "assistant",
            "content": (
                f"🎨 **Images Generated!**\n"
                f"*Model:* {model_used}\n"
                f"*Steps:* {steps} | *CFG:* {guidance} | *Seed:* {seed_display}\n"
                f"*Reprompt Technique:* {reprompt_used}\n"
                f"*Original Prompt:* {prompt}\n\n"
                f"*Repromt:* {reprompt if reprompt else 'N/A'}\n"
                # Audit trail of the augmentation. For TR this is the LLM's
                # extended-thinking trace; for TRD it is the sampler decision
                # log (drawn labels, weights and preserved user traits).
                f"*Reprompt Audit Trail:* \n {framework.ReasoningHistory[str(framework.NumberOfReprompt-1)] if reprompt else 'N/A'}"
            )
        })
        
        return history_clean, image_original, image_reprompt
    
    except Exception as e:
        # ==============================================
        # ERROR HANDLING
        # ==============================================
        # If generation fails, append error message to chat
        history_clean.append({
            "role": "assistant",
            "content": f"⚠️ **Error in generation:** {str(e)}"
        })
        
        return history_clean, None, None


def append_user_message(message, history):
    """
    Append user message to chat history and clear input field.
    
    This is a helper function called when the user submits a prompt.
    It:
    1. Adds the message to the history
    2. Clears the input field
    3. Returns both for updating the UI
    
    Args:
        message (str): The user's input prompt
        history (list): Current chat history
    
    Returns:
        tuple: (empty_string, updated_history)
    """
    return "", history + [{"role": "user", "content": message}]


def toggle_visible(framework_selected):
    """
    Toggle visibility of a component that is only relevant when a framework runs.

    Used for the reprompted-image panel: with "None Framework" selected there is
    no augmented prompt, so there is no second image to show.

    Args:
        framework_selected (str): Name of selected framework

    Returns:
        gr.Row: Updated row visibility state
    """
    return gr.Row(visible=framework_selected != "None Framework")


def toggle_framework_inputs(framework_selected):
    """
    Toggle the two framework configuration rows independently.

    The configuration panel is split in two because the frameworks need
    different inputs:

    - Common row (strategy + seed): shown for any active framework. Both TR and
      TRD accept a "timeline"/"dice" strategy and a reproducibility seed.
    - LLM row (url, API key, model id, reasoning effort): shown only for
      controllers that actually reach an LLM backend. TRD samples the taxonomy
      offline, so leaving those fields visible would suggest a dependency that
      does not exist.

    Args:
        framework_selected (str): Name of selected framework

    Returns:
        tuple: (common_row_update, llm_row_update)
    """
    uses_framework = framework_selected != "None Framework"
    uses_llm = FRAMEWORKS_REQUIRING_LLM.get(framework_selected, False)

    return gr.Row(visible=uses_framework), gr.Row(visible=uses_llm)


# =============================================================================
# GRADIO UI DEFINITION
# =============================================================================

with gr.Blocks(theme=gr.themes.Base()) as ui:
    """
    Gradio interface definition using Blocks API for maximum control.
    
    Layout Structure:
    ┌─────────────────────────────────────────────────────────────────┐
    │              IMAGE DIFFUSION RESEARCH TERMINAL                  │
    ├─────────────────────────────────────────────────────────────────┤
    │  [Model Dropdown] [Framework Dropdown] [Load Button]            │
    │  [Strategy + Seed Row] (hidden until a framework is selected)   │
    │  [LLM Backend Row] (hidden unless the framework uses an LLM)    │
    │  [Status Text]                                                   │
    ├─────────────────────────────────────────────────────────────────┤
    │  [Chat History]              │  [Image Original]               │
    │  [Prompt Input]              │  [Image Reprompt] (hidden)      │
    ├─────────────────────────────────────────────────────────────────┤
    │  Pipeline Parameters: [Steps] [CFG] [Seed] [Width] [Height]   │
    └─────────────────────────────────────────────────────────────────┘
    """
    
    # ==============================================
    # TITLE
    # ==============================================
    gr.Markdown("# 🧪 Image Diffusion Research Terminal")

    # ==============================================
    # MODEL & FRAMEWORK SELECTION GROUP
    # ==============================================
    with gr.Group():
        # Row 1: Model and Framework Selection
        with gr.Row():
            # Dropdown for selecting the text-to-image model
            model_dropdown = gr.Dropdown(
                choices=list(MODEL_CONFIG.keys()),
                label="Select the TTI Model",
                value="FLUX.1-dev"  # Default to FLUX.1-dev
            )
            
            # Dropdown for selecting the augmentation framework
            Framework_Dropdown = gr.Dropdown(
                choices=list(FRAMEWORKS.keys()),
                label="Select Framework",
                value="None Framework"  # Default to no framework
            )

            # Button to trigger model and framework loading
            load_btn = gr.Button("⬇️ Load model and framework", variant="primary")

        # Row 2: Framework Configuration - common to every framework
        # (Hidden by default, revealed as soon as a framework is selected)
        with gr.Row(visible=False) as input_row_framework_common:
            # Augmentation strategy.
            # Both controllers accept the same two names, but interpret them
            # differently: TR loads the matching system prompt, TRD runs the
            # matching sampling algorithm.
            Type = gr.Dropdown(
                choices=["timeline", "dice"],
                label="Type of Reprompt",
                value="dice"
            )

            # Reproducibility seed.
            # Seeds the LLM call for TR, and the weighted sampler for TRD.
            seed_of_inference = gr.Textbox(
                label="Reprompt seed",
                placeholder="42",
                value="42"
            )

        # Row 3: LLM Backend Configuration
        # Only shown for controllers that talk to an LLM (currently TR).
        # TaxonomicRepromptDraw runs fully offline, so this row stays hidden.
        with gr.Row(visible=False) as input_row_framework_llm:
            Machine = gr.Textbox(
                label="Machine url",
                placeholder="http://[you_ip]:1234/v1"
            )
            Api_Key = gr.Textbox(
                label="Api Key",
                placeholder="sk-[KEY] or lm-studio for LM Studio framework"
            )
            LLM_Reprompt = gr.Textbox(
                label="LLM",
                placeholder="openai/gpt-oss-120b"
            )

            # Extended Thinking Configuration
            Reasoning_Effort = gr.Dropdown(
                choices=["low", "medium", "high"],
                label="Reasoning Effort",
                value="high"
            )

        # Status Display
        status_text = gr.Textbox(
            label="System Status",
            value="Waiting for model and framework initialize....",
            interactive=False
    )
        
    # ==============================================
    # GENERATION INTERFACE
    # ==============================================
    with gr.Row():
        # Left Column: Chat and Text Input
        with gr.Column(scale=1):
            # Chat history display
            chatbot = gr.Chatbot(height=500)
            
            # Prompt input field
            message = gr.Textbox(
                label="Prompt",
                placeholder="Generate an image of a handsome man..."
            )

        # Right Column: Image Outputs
        with gr.Column(scale=1):
            # Original image (always visible)
            image_output_original = gr.Image(
                height=500,
                interactive=False,
                label="Image without Reprompt"
            )
            
            # Reprompted image (hidden if no framework active)
            with gr.Row(visible=False) as input_row_reprompt_image:
                image_output_reprompt = gr.Image(
                    height=500,
                    interactive=False,
                    label="Image with Reprompt"
                )

    # ==============================================
    # ADVANCED PIPELINE PARAMETERS
    # ==============================================
    with gr.Accordion("⚙️ Pipeline's Parameters", open=True):
        # Row 1: Steps, CFG, Seed
        with gr.Row():
            steps_slider = gr.Slider(
                minimum=1,
                maximum=100,
                value=28,
                step=1,
                label="Steps"
            )
            guidance_slider = gr.Slider(
                minimum=0.0,
                maximum=20.0,
                value=3.5,
                step=0.1,
                label="CFG"
            )
            seed_input = gr.Number(
                value=-1,
                label="Seed (-1 for randomized)",
                precision=0
            )
        
        # Row 2: Width and Height
        with gr.Row():
            width_slider = gr.Slider(
                minimum=256,
                maximum=1536,
                value=1024,
                step=32,
                label="Width"
            )
            height_slider = gr.Slider(
                minimum=256,
                maximum=1536,
                value=1024,
                step=32,
                label="Height"
            )
    

    # ==============================================
    # EVENT HANDLERS
    # ==============================================
    
    # When model selection changes, update default parameter values
    model_dropdown.change(
        update_ui_sliders,
        inputs=[model_dropdown],
        outputs=[steps_slider, guidance_slider]
    )
    
    # When framework selection changes, show/hide each configuration row.
    # The LLM row only appears for controllers that use an LLM backend.
    Framework_Dropdown.change(
        fn=toggle_framework_inputs,
        inputs=Framework_Dropdown,
        outputs=[input_row_framework_common, input_row_framework_llm]
    )
    
    # When framework selection changes, show/hide reprompt image output
    Framework_Dropdown.change(
        fn=toggle_visible,
        inputs=Framework_Dropdown,
        outputs=input_row_reprompt_image
    )
    
    # When Load button is clicked, switch model and framework
    load_btn.click(
        switch_model,
        inputs=[
            model_dropdown,
            Framework_Dropdown,
            LLM_Reprompt,
            Machine,
            Type,
            Api_Key,
            Reasoning_Effort,
            seed_of_inference
        ],
        outputs=[status_text]
    )
    
    # When user submits prompt:
    # 1. Append message to history
    # 2. Generate images
    message.submit(
        append_user_message,
        inputs=[message, chatbot],
        outputs=[message, chatbot]
    ).then(
        handle_chat,
        inputs=[chatbot, steps_slider, guidance_slider, width_slider, height_slider, seed_input],
        outputs=[chatbot, image_output_original, image_output_reprompt]
    )


# =============================================================================
# APPLICATION ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    # Launch the Gradio interface
    # inbrowser=True: automatically opens browser at startup
    # debug=True: enables debug mode for development
    ui.launch(inbrowser=True, debug=True)
