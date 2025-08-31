"""
Isolated inference functions for longitudinal segmentation model.

This module provides core preprocessing functions and inference capabilities
for the longitudinal segmentation model using TorchScript exports.
"""

import torch
import torchio as tio
from typing import Tuple, Optional, Dict, Union
from monai.metrics import DiceMetric


def clamp_and_rescale_intensity(tensor: torch.Tensor) -> torch.Tensor:
    """
    Apply intensity clamping and rescaling using TorchIO transforms.
    
    Args:
        tensor: Input tensor with shape [C, D, H, W], [D, H, W], or [1, C, D, H, W]
        
    Returns:
        Processed tensor with intensities clamped to (-1000, 400) and rescaled to (0, 1)
    """
    # Ensure tensor has proper shape for TorchIO (4D: [C, D, H, W])
    original_shape = tensor.shape
    if tensor.ndim == 3:  # [D, H, W] -> [1, D, H, W]
        tensor = tensor.unsqueeze(0)
    elif tensor.ndim == 5:  # [1, C, D, H, W] -> [C, D, H, W]
        tensor = tensor.squeeze(0)
    elif tensor.ndim != 4:
        raise ValueError(f"Expected tensor with 3, 4, or 5 dimensions, got {tensor.ndim}")
    
    # Create TorchIO subject for processing
    subject = tio.Subject(image=tio.ScalarImage(tensor=tensor))
    
    # Apply transforms
    transform = tio.Compose([
        tio.Clamp(out_min=-1000, out_max=400),
        tio.RescaleIntensity(out_min_max=(0, 1)),
    ])
    
    transformed = transform(subject)
    processed_tensor = transformed.image.tensor
    
    # Return tensor with same number of dimensions as input
    if len(original_shape) == 3:
        processed_tensor = processed_tensor.squeeze(0)  # [1, D, H, W] -> [D, H, W]
    elif len(original_shape) == 5:
        processed_tensor = processed_tensor.unsqueeze(0)  # [C, D, H, W] -> [1, C, D, H, W]
    
    return processed_tensor


def binarize_mask(mask_tensor: torch.Tensor) -> torch.Tensor:
    """
    Convert multi-label mask to binary format.
    
    Args:
        mask_tensor: Input mask tensor with shape [C, D, H, W] or [1, C, D, H, W]
        
    Returns:
        Binary mask tensor where any non-zero value becomes 1
    """
    return (mask_tensor > 0).to(torch.int64)


def validate_tensor_shape(tensor: torch.Tensor, expected_dims: int = 4) -> torch.Tensor:
    """
    Validate and normalize tensor shape to expected dimensions.
    
    Args:
        tensor: Input tensor
        expected_dims: Expected number of dimensions (default: 4 for [C, D, H, W])
        
    Returns:
        Tensor with validated shape
        
    Raises:
        ValueError: If tensor shape is invalid
    """
    if tensor.ndim == expected_dims - 1:
        # Add channel dimension if missing
        tensor = tensor.unsqueeze(0)
    elif tensor.ndim == expected_dims + 1:
        # Remove batch dimension if present
        tensor = tensor.squeeze(0)
    elif tensor.ndim != expected_dims:
        raise ValueError(f"Expected tensor with {expected_dims} dimensions, got {tensor.ndim}")
    
    return tensor


def ensure_device_placement(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    """
    Ensure tensor is placed on the specified device.
    
    Args:
        tensor: Input tensor
        device: Target device
        
    Returns:
        Tensor on the specified device
    """
    return tensor.to(device)


def prepare_dual_encoder_inputs(
    baseline_image: torch.Tensor,
    baseline_mask: torch.Tensor,
    followup_image: torch.Tensor,
    device: Optional[torch.device] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Prepare dual-encoder inputs for the longitudinal segmentation model.
    
    Creates bl_input by concatenating baseline image with baseline mask,
    and fu_input by concatenating followup image with zeros (no prior heatmap).
    
    Args:
        baseline_image: Preprocessed baseline image tensor [C, D, H, W]
        baseline_mask: Binarized baseline mask tensor [C, D, H, W]
        followup_image: Preprocessed followup image tensor [C, D, H, W]
        device: Target device for tensors
        
    Returns:
        Tuple of (bl_input, fu_input) tensors ready for model inference
        
    Raises:
        ValueError: If tensor shapes are incompatible
    """
    # Validate input shapes
    baseline_image = validate_tensor_shape(baseline_image, 4)
    baseline_mask = validate_tensor_shape(baseline_mask, 4)
    followup_image = validate_tensor_shape(followup_image, 4)
    
    # Check spatial dimensions match
    if baseline_image.shape[1:] != baseline_mask.shape[1:]:
        raise ValueError("Baseline image and mask must have matching spatial dimensions")
    if baseline_image.shape[1:] != followup_image.shape[1:]:
        raise ValueError("Baseline and followup images must have matching spatial dimensions")
    
    # Handle device placement
    if device is not None:
        baseline_image = ensure_device_placement(baseline_image, device)
        baseline_mask = ensure_device_placement(baseline_mask, device)
        followup_image = ensure_device_placement(followup_image, device)
    
    # Create dual-encoder inputs
    bl_input = torch.cat([baseline_image, baseline_mask], dim=0)  # [2, D, H, W]
    
    # Create zeros tensor with same shape as followup_image for no prior
    zeros_prior = torch.zeros_like(followup_image)
    fu_input = torch.cat([followup_image, zeros_prior], dim=0)  # [2, D, H, W]
    
    return bl_input, fu_input


def preprocess_inputs(
    baseline_image: torch.Tensor,
    baseline_mask: torch.Tensor,
    followup_image: torch.Tensor,
    device: Optional[torch.device] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Complete preprocessing pipeline for model inputs.
    
    Applies intensity clamping/rescaling to images, binarizes masks,
    and prepares dual-encoder inputs.
    
    Args:
        baseline_image: Raw baseline image tensor
        baseline_mask: Raw baseline mask tensor
        followup_image: Raw followup image tensor
        device: Target device for processing
        
    Returns:
        Tuple of (bl_input, fu_input) ready for model inference
    """
    # Apply intensity preprocessing to images
    baseline_image_processed = clamp_and_rescale_intensity(baseline_image)
    followup_image_processed = clamp_and_rescale_intensity(followup_image)
    
    # Binarize baseline mask
    baseline_mask_binary = binarize_mask(baseline_mask)
    
    # Prepare dual-encoder inputs
    bl_input, fu_input = prepare_dual_encoder_inputs(
        baseline_image_processed,
        baseline_mask_binary,
        followup_image_processed,
        device
    )
    
    return bl_input, fu_input


def load_model(model_path: str, device: Optional[torch.device] = None) -> torch.jit.ScriptModule:
    """
    Load TorchScript model for inference.
    
    Args:
        model_path: Path to the TorchScript model file
        device: Target device for model (auto-detected if None)
        
    Returns:
        Loaded TorchScript model ready for inference
        
    Raises:
        FileNotFoundError: If model_path does not exist
        RuntimeError: If model loading fails
    """
    # Auto-detect device if not specified
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load TorchScript model
    model = torch.jit.load(model_path, map_location=device)
    model.eval()
    
    return model


# Global model cache to avoid reloading the same model
_model_cache = {}


def predict_longitudinal(
    model_path: str,
    baseline_image: torch.Tensor,
    baseline_mask: torch.Tensor,
    followup_image: torch.Tensor,
    followup_mask: Optional[torch.Tensor] = None,
    device: Optional[torch.device] = None
) -> Dict[str, Union[torch.Tensor, float]]:
    """
    Perform longitudinal segmentation inference using TorchScript model.
    
    Args:
        model_path: Path to the TorchScript model file
        baseline_image: Baseline image tensor [1, D, H, W] or [D, H, W]
        baseline_mask: Baseline mask tensor [1, D, H, W] or [D, H, W]
        followup_image: Followup image tensor [1, D, H, W] or [D, H, W]
        followup_mask: Optional ground truth followup mask for evaluation
        device: Target device for inference (auto-detected if None)
        
    Returns:
        Dictionary containing:
            - 'prediction': Predicted followup mask tensor [1, D, H, W]
            - 'dice_score': Optional Dice score if ground truth provided
            - 'processing_time': Inference time in seconds
            
    Raises:
        FileNotFoundError: If model_path does not exist
        RuntimeError: If model loading or inference fails
        ValueError: If tensor shapes are invalid
    """
    import time
    start_time = time.time()
    
    # Auto-detect device if not specified
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load model with caching
    cache_key = (model_path, str(device))
    if cache_key not in _model_cache:
        _model_cache[cache_key] = load_model(model_path, device)
    model = _model_cache[cache_key]
    
    # Preprocess inputs
    bl_input, fu_input = preprocess_inputs(
        baseline_image, baseline_mask, followup_image, device
    )
    
    # Add batch dimension for model inference
    bl_input_batch = bl_input.unsqueeze(0)  # [1, 2, D, H, W]
    fu_input_batch = fu_input.unsqueeze(0)  # [1, 2, D, H, W]
    
    # Execute model inference
    with torch.no_grad():
        model_output = model(bl_input_batch, fu_input_batch)
    
    # Process model output to extract prediction mask
    # Assuming model returns logits, apply sigmoid and threshold
    if isinstance(model_output, (list, tuple)):
        # Handle multi-output models (take first output)
        prediction_logits = model_output[0]
    else:
        prediction_logits = model_output
    
    # Handle multi-class output (take foreground class if 2 channels)
    if prediction_logits.shape[1] == 2:  # [1, 2, D, H, W] - background and foreground
        # Take foreground class (index 1)
        prediction_logits = prediction_logits[:, 1:2, ...]  # [1, 1, D, H, W]
    
    # Apply sigmoid and threshold to get binary prediction
    prediction_probs = torch.sigmoid(prediction_logits)
    prediction_mask = (prediction_probs > 0.5).to(torch.int64)  # Very low threshold to test
    
    # Ensure prediction has correct shape [1, D, H, W]
    if prediction_mask.ndim == 5:  # [1, 1, D, H, W]
        prediction_mask = prediction_mask.squeeze(1)  # [1, D, H, W]
    elif prediction_mask.ndim == 3:  # [D, H, W]
        prediction_mask = prediction_mask.unsqueeze(0)  # [1, D, H, W]
    
    processing_time = time.time() - start_time
    
    # Prepare result dictionary
    result = {
        'prediction': prediction_mask,
        'processing_time': processing_time
    }
    
    # Calculate Dice score if ground truth is provided
    if followup_mask is not None:
        # Binarize ground truth mask
        followup_mask_binary = binarize_mask(followup_mask)
        
        # Ensure ground truth has same shape as prediction
        followup_mask_binary = validate_tensor_shape(followup_mask_binary, 4)
        if followup_mask_binary.shape[0] != prediction_mask.shape[0]:
            followup_mask_binary = followup_mask_binary.unsqueeze(0)
        
        # Move to same device as prediction
        followup_mask_binary = followup_mask_binary.to(prediction_mask.device)
        
        # Calculate Dice score using MONAI
        dice_metric = DiceMetric(include_background=True, reduction="mean")
        dice_score = dice_metric(prediction_mask.unsqueeze(0), followup_mask_binary.unsqueeze(0))
        result['dice_score'] = float(dice_score.item())
    
    return result


def clear_model_cache():
    """Clear the model cache to free memory."""
    global _model_cache
    _model_cache.clear()


class LongitudinalPredictor:
    """
    Class-based predictor for longitudinal segmentation inference.
    
    Loads the model once during initialization and provides efficient
    inference for multiple samples.
    """
    
    def __init__(self, model_path: str, device: Optional[torch.device] = None):
        """
        Initialize the predictor with a TorchScript model.
        
        Args:
            model_path: Path to the TorchScript model file
            device: Target device for inference (auto-detected if None)
            
        Raises:
            FileNotFoundError: If model_path does not exist
            RuntimeError: If model loading fails
        """
        self.model_path = model_path
        
        # Auto-detect device if not specified
        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.device = device
        
        # Load model once during initialization
        self.model = load_model(model_path, device)
        
    def predict(
        self,
        baseline_image: torch.Tensor,
        baseline_mask: torch.Tensor,
        followup_image: torch.Tensor,
        followup_mask: Optional[torch.Tensor] = None
    ) -> Dict[str, Union[torch.Tensor, float]]:
        """
        Perform longitudinal segmentation inference.
        
        Args:
            baseline_image: Baseline image tensor [1, D, H, W] or [D, H, W]
            baseline_mask: Baseline mask tensor [1, D, H, W] or [D, H, W]
            followup_image: Followup image tensor [1, D, H, W] or [D, H, W]
            followup_mask: Optional ground truth followup mask for evaluation
            
        Returns:
            Dictionary containing:
                - 'prediction': Predicted followup mask tensor [1, D, H, W]
                - 'dice_score': Optional Dice score if ground truth provided
                - 'processing_time': Inference time in seconds
                
        Raises:
            RuntimeError: If inference fails
            ValueError: If tensor shapes are invalid
        """
        import time
        start_time = time.time()
        
        # Preprocess inputs
        bl_input, fu_input = preprocess_inputs(
            baseline_image, baseline_mask, followup_image, self.device
        )
        
        # Add batch dimension for model inference
        bl_input_batch = bl_input.unsqueeze(0)  # [1, 2, D, H, W]
        fu_input_batch = fu_input.unsqueeze(0)  # [1, 2, D, H, W]
        
        # Execute model inference
        with torch.no_grad():
            model_output = self.model(bl_input_batch, fu_input_batch)
        
        # Process model output to extract prediction mask
        # Assuming model returns logits, apply sigmoid and threshold
        if isinstance(model_output, (list, tuple)):
            # Handle multi-output models (take first output)
            prediction_logits = model_output[0]
        else:
            prediction_logits = model_output
        
        # Handle multi-class output (take foreground class if 2 channels)
        if prediction_logits.shape[1] == 2:  # [1, 2, D, H, W] - background and foreground
            # Take foreground class (index 1)
            prediction_logits = prediction_logits[:, 1:2, ...]  # [1, 1, D, H, W]
        
        # Apply sigmoid and threshold to get binary prediction
        prediction_probs = torch.sigmoid(prediction_logits)
        prediction_mask = (prediction_probs > 0.1).to(torch.int64)  # Very low threshold to test
        
        # Ensure prediction has correct shape [1, D, H, W]
        if prediction_mask.ndim == 5:  # [1, 1, D, H, W]
            prediction_mask = prediction_mask.squeeze(1)  # [1, D, H, W]
        elif prediction_mask.ndim == 3:  # [D, H, W]
            prediction_mask = prediction_mask.unsqueeze(0)  # [1, D, H, W]
        
        processing_time = time.time() - start_time
        
        # Prepare result dictionary
        result = {
            'prediction': prediction_mask,
            'processing_time': processing_time
        }
        
        # Calculate Dice score if ground truth is provided
        if followup_mask is not None:
            # Binarize ground truth mask
            followup_mask_binary = binarize_mask(followup_mask)
            
            # Ensure ground truth has same shape as prediction
            followup_mask_binary = validate_tensor_shape(followup_mask_binary, 4)
            if followup_mask_binary.shape[0] != prediction_mask.shape[0]:
                followup_mask_binary = followup_mask_binary.unsqueeze(0)
            
            # Move to same device as prediction
            followup_mask_binary = followup_mask_binary.to(prediction_mask.device)
            
            # Calculate Dice score using MONAI
            dice_metric = DiceMetric(include_background=True, reduction="mean")
            dice_score = dice_metric(prediction_mask.unsqueeze(0), followup_mask_binary.unsqueeze(0))
            result['dice_score'] = float(dice_score.item())
        
        return result
    
    def __repr__(self):
        return f"LongitudinalPredictor(model_path='{self.model_path}', device='{self.device}')"