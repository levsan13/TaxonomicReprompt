"""
=============================================================================
Model Loading and VRAM Management Module - TaxonomicReprompt Platform
=============================================================================

This module provides the Model class for loading text-to-image (TTI) diffusion
models and managing GPU VRAM efficiently. It handles model initialization,
error handling, and cleanup of memory resources.

Features:
- Dynamic model loading from configuration
- VRAM cleanup and garbage collection
- Comprehensive error handling
- Device management (GPU/CPU)

Author: Sergio Levy Nobre dos Santos - Universidade Federal do Ceará - UFC - Fortaleza, Ceará, Brazil
License: Academic Research
"""

import torch
import gc
from model_config import MODEL_CONFIG


# =============================================================================
# MODEL LOADER CLASS
# =============================================================================

class Model:
    """
    Manages the lifecycle of text-to-image diffusion models.
    
    This class handles:
    - Loading selected models from the model registry
    - Managing the diffusion pipeline
    - Freeing GPU memory when switching models
    - Error handling and status reporting
    
    Attributes:
        model_name (str): The name of the model to load (must be in MODEL_CONFIG)
        pipe: The diffusers pipeline object (None until load_selected_model is called)
    """
    
    def __init__(self, model_name):
        """
        Initialize the Model loader.
        
        Args:
            model_name (str): Name of the model from MODEL_CONFIG keys.
                            Example: "FLUX.1-dev", "Stable Diffusion 3.5 Large"
        """
        self.model_name = model_name
        self.pipe = None

    def load_selected_model(self):
        """
        Load the selected model pipeline.
        
        This method:
        1. Retrieves the model configuration from MODEL_CONFIG
        2. Calls the pipeline factory function to instantiate the model
        3. Stores the pipeline in self.pipe
        4. Returns a status message (success or error)
        
        The model loading may take significant time and VRAM depending on the
        selected model. Users should expect delays during the first load.
        
        Returns:
            str: Status message indicating success or failure.
                 - Success: "✅ Model {name} loaded successfully onto GPU!"
                 - Failure: "❌ Error loading {name}: {error_details}"
        """
        # ==============================================
        # PIPELINE LOADING PHASE
        # ==============================================
        try:
            # Fetch model configuration from the central registry
            print(f"Loading {self.model_name}... This will require a lot of VRAM.")
            config = MODEL_CONFIG[self.model_name]
            
        except Exception as e:
            # Return error if model is not found in registry
            return f"❌ Error loading {self.model_name}: {str(e)}"

        try:
            # Call the factory function to instantiate and initialize the pipeline
            # This is where the actual model weights are downloaded from HF Hub
            # and placed on the GPU
            self.pipe = config["pipe_fun"]()
            return f"✅ Model {self.model_name} loaded successfully onto GPU!"
            
        except Exception as e:
            # Return detailed error message if pipeline initialization fails
            return f"❌ Error loading {self.model_name}: {str(e)}"

    def free_vram_model(self):
        """
        Free GPU memory occupied by the current model.
        
        This method is called before loading a new model to prevent VRAM overflow.
        It performs:
        1. Deletion of the pipeline object
        2. CUDA cache clearing
        3. Python garbage collection
        
        The garbage collection is important because large objects sometimes persist
        in memory even after deletion until the garbage collector runs.
        
        Returns:
            int: Status code (0 = success, primarily for monitoring)
        """
        if self.pipe is not None:
            # Log the unloading action for debugging purposes
            print(f"Unloading {self.model_name} from VRAM...")
            
            # Delete the pipeline object reference
            del self.pipe
            
            # Clear CUDA cache to ensure memory is actually freed
            torch.cuda.empty_cache()
            
            # Force Python garbage collection to clean up large objects
            gc.collect()
            
            return 0
        
        # Return 0 if no model was loaded (safe no-op)
        return 0
