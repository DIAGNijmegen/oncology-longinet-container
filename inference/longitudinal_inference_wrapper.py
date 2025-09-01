#!/usr/bin/env python3
"""
Longitudinal Inference Wrapper

A simple, user-friendly wrapper that combines VOI processing and longitudinal inference
into a single interface. This class abstracts away the complexity of VOI extraction,
model inference, and prediction reconstruction, providing a clean API for end users.

Usage:
    wrapper = LongitudinalInferenceWrapper(model_path="path/to/model.pt")
    result = wrapper.predict_case(
        bl_image_path="bl_image.nii.gz",
        bl_mask_path="bl_mask.nii.gz", 
        bl_points_path="bl_points.json",
        fu_image_path="fu_image.nii.gz",
        fu_points_path="fu_points.json",
        output_path="prediction.nii.gz",
        fu_mask_path="fu_mask.nii.gz"  # Optional for evaluation
    )
"""

import os
import time
from typing import Dict, List, Tuple, Any, Optional
import torch
import numpy as np

from .voi_processor import VolumeProcessor, VOISample, tensor_to_sitk_image
from .isolated_inference_simple import LongitudinalPredictor, predict_longitudinal


class LongitudinalInferenceWrapper:
    """
    Simple wrapper for longitudinal lesion segmentation inference.
    
    This class combines VOI processing and model inference into a single,
    easy-to-use interface. It handles VOI extraction, inference, and 
    reconstruction internally, requiring only file paths from the user.
    """
    
    def __init__(self, model_path: str, voi_size: Tuple[int, int, int] = (64, 128, 128)):
        """
        Initialize the longitudinal inference wrapper.
        
        Args:
            model_path: Path to the TorchScript model file
            voi_size: VOI dimensions as (z, y, x) tuple (default: 64x128x128)
            
        Raises:
            FileNotFoundError: If model_path does not exist
            RuntimeError: If model loading fails
        """
        self.model_path = model_path
        self.voi_size = voi_size
        
        # Validate model path
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        # Initialize components
        try:
            print(f"Loading model from {model_path}...")
            self.predictor = LongitudinalPredictor(model_path)
            self.volume_processor = VolumeProcessor(voi_size=voi_size)
            print("✓ Model loaded successfully")
        except Exception as e:
            raise RuntimeError(f"Failed to initialize model: {e}")
    
    def predict_case(self, 
                     bl_image_path: str,
                     bl_mask_path: str, 
                     bl_points_path: str,
                     fu_image_path: str,
                     fu_points_path: str,
                     output_path: str,
                     fu_mask_path: Optional[str] = None,
                     debug_save_vois: bool = False,
                     debug_output_dir: str = None) -> Dict[str, Any]:
        """
        Perform longitudinal segmentation on a complete case.
        
        Args:
            bl_image_path: Path to baseline image volume
            bl_mask_path: Path to baseline mask volume
            bl_points_path: Path to baseline clickpoints JSON
            fu_image_path: Path to follow-up image volume
            fu_points_path: Path to follow-up clickpoints JSON
            output_path: Path where prediction will be saved
            fu_mask_path: Optional path to follow-up mask for evaluation
            debug_save_vois: TEMPORARY - Save VOIs for debugging (default: False)
            debug_output_dir: TEMPORARY - Directory to save debug VOIs
            
        Returns:
            Dictionary containing:
                - 'output_path': Path where prediction was saved
                - 'processing_time': Total processing time in seconds
                - 'num_lesions': Number of lesions processed
                - 'dice_scores': List of Dice scores per lesion (if fu_mask_path provided)
                - 'mean_dice': Mean Dice score (if fu_mask_path provided)
                - 'voi_samples': TEMPORARY - VOI samples for debugging (if debug_save_vois=True)
                
        Raises:
            FileNotFoundError: If any required input file is missing
            ValueError: If file formats are invalid
            RuntimeError: If processing fails
        """
        start_time = time.time()
        
        # Validate input files
        self._validate_input_files(bl_image_path, bl_mask_path, bl_points_path,
                                   fu_image_path, fu_points_path, fu_mask_path)
        
        # Validate output path
        self._validate_output_path(output_path)
        
        print(f"Processing longitudinal case...")
        print(f"  Baseline: {os.path.basename(bl_image_path)}")
        print(f"  Follow-up: {os.path.basename(fu_image_path)}")
        print(f"  Output: {os.path.basename(output_path)}")
        
        try:
            # Process case to generate VOI samples
            print("Extracting VOI samples...")
            voi_samples = self.volume_processor.process_case(
                bl_image_path=bl_image_path,
                bl_mask_path=bl_mask_path,
                bl_points_path=bl_points_path,
                fu_image_path=fu_image_path,
                fu_points_path=fu_points_path,
                fu_mask_path=fu_mask_path
            )
            
            if not voi_samples:
                raise RuntimeError("No valid VOI samples generated from the case")
            
            print(f"Generated {len(voi_samples)} VOI samples")
            
            # TEMPORARY DEBUG: Save VOIs if requested (needed for disk reload path)
            if debug_save_vois and debug_output_dir:
                self._save_debug_vois(voi_samples, debug_output_dir, "wrapper")
            
            # Run inference on each VOI sample
            print("Running inference...")
            predictions = []
            dice_scores = []
            
            for i, sample in enumerate(voi_samples):
                print(f"  Processing lesion {i+1}/{len(voi_samples)} (ID: {sample.lesion_id})")
                
                # Prefer robust disk-reload inference when debug saving is enabled
                if debug_save_vois and debug_output_dir:
                    lesion_dir = os.path.join(debug_output_dir, "wrapper", f"lesion_{sample.lesion_id}")
                    result = self._predict_from_disk_lesion(lesion_dir)
                else:
                    # Convert in-memory VOIs to TorchIO tensors to ensure canonical orientation
                    bl_img_t, bl_mask_t, fu_img_t, fu_mask_t = self._to_torchio_tensors(sample)
                    # Run inference via the same function used in the isolated path
                    result = predict_longitudinal(
                        self.model_path,
                        baseline_image=bl_img_t,
                        baseline_mask=bl_mask_t,
                        followup_image=fu_img_t,
                        followup_mask=fu_mask_t,
                    )
                
                # Ensure prediction has correct shape (remove batch dimension if present)
                prediction = result['prediction']
                if prediction.ndim == 4 and prediction.shape[0] == 1:
                    prediction = prediction.squeeze(0)  # Remove batch dimension

                # --- FIX: Apply orientation correction based on visual inspection ---
                # The model output tensor needs a horizontal flip and a 90-degree CCW rotation
                # in the axial (y,x) plane to match the NIfTI RAI orientation.
                pred_np = prediction.cpu().numpy()
                # 1. Horizontal flip across the x-axis (axis 2 in z,y,x)
                pred_np = np.flip(pred_np, axis=2).copy() # Use .copy() to avoid negative stride issues
                # 2. Rotate 90 degrees counter-clockwise in the y,x plane (axes 1 and 2)
                pred_np = np.rot90(pred_np, k=1, axes=(1, 2)).copy()
                prediction = torch.from_numpy(pred_np).to(prediction.device)
                # --- END FIX ---

                predictions.append(prediction)
                
                # TEMPORARY DEBUG: Save prediction if requested
                if debug_save_vois and debug_output_dir:
                    self._save_debug_prediction(
                        prediction,
                        sample.lesion_id,
                        sample.spatial_transform,
                        debug_output_dir,
                        "wrapper",
                    )
                    # Additional A/B debug: reload VOIs from disk and re-run prediction
                    try:
                        self._ab_debug_rerun_from_disk(
                            lesion_id=sample.lesion_id,
                            debug_output_dir=debug_output_dir,
                            fu_mask_available=sample.followup_mask is not None,
                        )
                    except Exception as dbg_e:
                        print(f"Warning: A/B debug rerun failed for lesion {sample.lesion_id}: {dbg_e}")
                
                # Collect Dice scores if available
                if 'dice_score' in result:
                    dice_scores.append(result['dice_score'])
                    print(f"    Dice score: {result['dice_score']:.3f}")
            
            # Reconstruct predictions with lesion ID assignment
            print("Reconstructing full volume prediction...")
            self.volume_processor.reconstruct_case_predictions(
                voi_samples=voi_samples,
                predictions=predictions,
                reference_volume_path=fu_image_path,
                output_path=output_path,
                fu_points_path=fu_points_path
            )
            
            # TEMPORARY DEBUG: Save full volume prediction if requested
            if debug_save_vois and debug_output_dir:
                self._save_debug_full_volume(output_path, debug_output_dir, "wrapper")
            
            processing_time = time.time() - start_time
            
            # Prepare results
            results = {
                'output_path': output_path,
                'processing_time': processing_time,
                'num_lesions': len(voi_samples)
            }
            
            # TEMPORARY DEBUG: Include VOI samples in results if requested
            if debug_save_vois:
                results['voi_samples'] = voi_samples
            
            # Add evaluation metrics if available
            if dice_scores:
                mean_dice = np.mean(dice_scores)
                results['dice_scores'] = dice_scores
                results['mean_dice'] = mean_dice
                
                print(f"\n📊 Evaluation Results:")
                print(f"  Individual Dice scores: {[f'{score:.3f}' for score in dice_scores]}")
                print(f"  Mean Dice score: {mean_dice:.3f}")
            
            print(f"\n✓ Processing completed in {processing_time:.2f}s")
            print(f"✓ Prediction saved to: {output_path}")
            
            return results
            
        except Exception as e:
            raise RuntimeError(f"Processing failed: {e}")
    
    def _save_debug_vois(self, voi_samples: List, debug_output_dir: str, method_name: str):
        """TEMPORARY DEBUG: Save VOI samples for visual inspection."""
        import SimpleITK as sitk
        import numpy as np
        
        method_dir = os.path.join(debug_output_dir, method_name)
        os.makedirs(method_dir, exist_ok=True)
        
        for sample in voi_samples:
            lesion_dir = os.path.join(method_dir, f"lesion_{sample.lesion_id}")
            os.makedirs(lesion_dir, exist_ok=True)
            
            # Save intensity statistics
            stats_file = os.path.join(lesion_dir, "intensity_stats.txt")
            with open(stats_file, 'w') as f:
                f.write(f"Intensity Statistics for Lesion {sample.lesion_id} (Wrapper Method)\n")
                f.write("="*60 + "\n")
            
            self._save_intensity_stats(sample.baseline_image, "BL_image", stats_file)
            self._save_intensity_stats(sample.followup_image, "FU_image", stats_file)
            self._save_intensity_stats(sample.baseline_mask, "BL_mask", stats_file)
            self._save_intensity_stats(sample.followup_mask, "FU_mask", stats_file)
            
            # Save baseline image
            self._save_tensor_as_nifti(
                sample.baseline_image,
                os.path.join(lesion_dir, "BL_image.nii.gz"),
                sample.spatial_transform,
                is_mask=False,
            )
            
            # Save follow-up image
            self._save_tensor_as_nifti(
                sample.followup_image,
                os.path.join(lesion_dir, "FU_image.nii.gz"),
                sample.spatial_transform,
                is_mask=False,
            )
            
            # Save baseline mask if available
            if sample.baseline_mask is not None:
                self._save_tensor_as_nifti(
                    sample.baseline_mask,
                    os.path.join(lesion_dir, "BL_mask.nii.gz"),
                    sample.spatial_transform,
                    is_mask=True,
                )
            
            # Save follow-up mask if available
            if sample.followup_mask is not None:
                self._save_tensor_as_nifti(
                    sample.followup_mask,
                    os.path.join(lesion_dir, "FU_mask.nii.gz"),
                    sample.spatial_transform,
                    is_mask=True,
                )
    
    def _save_debug_prediction(self, prediction: torch.Tensor, lesion_id: int, spatial_transform, debug_output_dir: str, method_name: str):
        """TEMPORARY DEBUG: Save prediction for visual inspection."""
        method_dir = os.path.join(debug_output_dir, method_name)
        lesion_dir = os.path.join(method_dir, f"lesion_{lesion_id}")
        os.makedirs(lesion_dir, exist_ok=True)
        
        self._save_tensor_as_nifti(
            prediction,
            os.path.join(lesion_dir, "FU_prediction.nii.gz"),
            spatial_transform,
            is_mask=True,
        )

    def _to_torchio_tensors(self, sample: VOISample):
        """Construct TorchIO images in-memory to normalize tensor orientation/dtype."""
        import torchio as tio
        import numpy as np
        # Build 4x4 affine from spacing/origin/direction
        spacing = np.array(sample.spatial_transform.spacing, dtype=float)
        origin = np.array(sample.spatial_transform.origin, dtype=float)
        direction = np.array(sample.spatial_transform.direction, dtype=float).reshape(3, 3)
        M = direction @ np.diag(spacing)
        affine = np.eye(4, dtype=float)
        affine[:3, :3] = M
        affine[:3, 3] = origin

        def to_scalar(t):
            # Ensure shape [1, D, H, W]
            if t.dim() == 3:
                t4 = t.unsqueeze(0)
            elif t.dim() == 4:
                t4 = t
            else:
                raise ValueError(f"Unexpected tensor dims: {t.dim()}")
            return tio.ScalarImage(tensor=t4, affine=affine).tensor

        def to_label(t):
            if t is None:
                return None
            if t.dim() == 3:
                t4 = t.unsqueeze(0)
            elif t.dim() == 4:
                t4 = t
            else:
                raise ValueError(f"Unexpected mask dims: {t.dim()}")
            return tio.LabelMap(tensor=t4, affine=affine).tensor

        bl_img_t = to_scalar(sample.baseline_image.float())
        bl_mask_t = to_label(sample.baseline_mask.float())
        fu_img_t = to_scalar(sample.followup_image.float())
        fu_mask_t = to_label(sample.followup_mask.float() if sample.followup_mask is not None else None)

        return bl_img_t, bl_mask_t, fu_img_t, fu_mask_t

    def _ab_debug_rerun_from_disk(self, lesion_id: int, debug_output_dir: str, fu_mask_available: bool) -> None:
        import torchio as tio
        from .isolated_inference_simple import predict_longitudinal
        method_dir = os.path.join(debug_output_dir, "wrapper")
        lesion_dir = os.path.join(method_dir, f"lesion_{lesion_id}")
        bl_img_path = os.path.join(lesion_dir, "BL_image.nii.gz")
        bl_mask_path = os.path.join(lesion_dir, "BL_mask.nii.gz")
        fu_img_path = os.path.join(lesion_dir, "FU_image.nii.gz")
        fu_mask_path = os.path.join(lesion_dir, "FU_mask.nii.gz") if fu_mask_available else None

        bl_img = tio.ScalarImage(bl_img_path).tensor
        bl_mask = tio.LabelMap(bl_mask_path).tensor
        fu_img_obj = tio.ScalarImage(fu_img_path)
        fu_img = fu_img_obj.tensor
        fu_mask = tio.LabelMap(fu_mask_path).tensor if fu_mask_path and os.path.exists(fu_mask_path) else None

        # Basic stats
        def stats(t):
            t = t.float()
            return float(t.min()), float(t.max()), float(t.mean())

        print(f"    [A/B] BL img stats (disk): min/max/mean = {stats(bl_img)}")
        print(f"    [A/B] FU img stats (disk): min/max/mean = {stats(fu_img)}")

        ab_result = predict_longitudinal(
            self.model_path,
            baseline_image=bl_img,
            baseline_mask=bl_mask,
            followup_image=fu_img,
            followup_mask=fu_mask,
        )

        # Save using SimpleITK with the VOI's own spatial metadata to guarantee alignment
        import SimpleITK as sitk
        import numpy as np
        out_path = os.path.join(lesion_dir, "FU_prediction_disk.nii.gz")
        # Load the VOI FU image we saved earlier to copy its metadata
        fu_img_sitk = sitk.ReadImage(os.path.join(lesion_dir, "FU_image.nii.gz"))
        pred_np = ab_result["prediction"].detach().cpu().numpy()
        if pred_np.ndim == 4 and pred_np.shape[0] == 1:
            pred_np = pred_np[0]
        # Ensure z,y,x ordering; match VOI FU image array shape
        fu_np = sitk.GetArrayFromImage(fu_img_sitk)
        if pred_np.shape != fu_np.shape:
            # Try common transpose from (H,W,D) -> (D,H,W)
            if pred_np.shape[::-1] == fu_np.shape:
                pred_np = np.transpose(pred_np, (2, 0, 1))
        # Binarize and cast to UInt8 for mask
        pred_np = (pred_np > 0).astype(np.uint8)
        pred_sitk = sitk.GetImageFromArray(pred_np)
        pred_sitk.SetSpacing(fu_img_sitk.GetSpacing())
        pred_sitk.SetOrigin(fu_img_sitk.GetOrigin())
        pred_sitk.SetDirection(fu_img_sitk.GetDirection())
        sitk.WriteImage(pred_sitk, out_path)
        dice = ab_result.get("dice_score")
        if dice is not None:
            print(f"    [A/B] Dice (disk rerun): {dice:.4f}")

    def _predict_from_disk_lesion(self, lesion_dir: str) -> Dict[str, Any]:
        import torchio as tio
        bl_img = tio.ScalarImage(os.path.join(lesion_dir, "BL_image.nii.gz")).tensor
        bl_mask = tio.LabelMap(os.path.join(lesion_dir, "BL_mask.nii.gz")).tensor
        fu_img = tio.ScalarImage(os.path.join(lesion_dir, "FU_image.nii.gz")).tensor
        fu_mask_path = os.path.join(lesion_dir, "FU_mask.nii.gz")
        fu_mask = tio.LabelMap(fu_mask_path).tensor if os.path.exists(fu_mask_path) else None
        return predict_longitudinal(
            self.model_path,
            baseline_image=bl_img,
            baseline_mask=bl_mask,
            followup_image=fu_img,
            followup_mask=fu_mask,
        )
    
    def _save_tensor_as_nifti(self, tensor: torch.Tensor, output_path: str, spatial_transform, is_mask: bool):
        """TEMPORARY DEBUG: Save tensor as NIfTI with spatial metadata and appropriate dtype."""
        import SimpleITK as sitk
        import numpy as np

        if spatial_transform is not None:
            sitk_image = tensor_to_sitk_image(tensor, spatial_transform)
        else:
            # Fallback: raw save without spatial metadata
            array = tensor.squeeze(0).cpu().numpy() if tensor.dim() == 4 else tensor.cpu().numpy()
            sitk_image = sitk.GetImageFromArray(array)

        if is_mask:
            # Binarize then cast to UInt8 for visualization
            arr = sitk.GetArrayFromImage(sitk_image)
            arr = (arr > 0.5).astype(np.uint8)
            sitk_image = sitk.GetImageFromArray(arr)
            if spatial_transform is not None:
                sitk_image.SetSpacing(tuple(spatial_transform.spacing))
                sitk_image.SetOrigin(tuple(spatial_transform.origin))
                sitk_image.SetDirection(spatial_transform.direction.flatten())
            sitk_image = sitk.Cast(sitk_image, sitk.sitkUInt8)
        else:
            # Ensure float32 for images
            sitk_image = sitk.Cast(sitk_image, sitk.sitkFloat32)

        sitk.WriteImage(sitk_image, output_path)
    
    def predict_case_with_coordinates(self,
                                      bl_image_path: str,
                                      bl_mask_path: str, 
                                      bl_coordinates: List[List[float]],
                                      fu_image_path: str,
                                      fu_coordinates: List[List[float]],
                                      output_path: str,
                                      fu_mask_path: Optional[str] = None) -> Dict[str, Any]:
        """
        Perform longitudinal segmentation with direct coordinate input.
        
        Args:
            bl_image_path: Path to baseline image volume
            bl_mask_path: Path to baseline mask volume
            bl_coordinates: List of baseline coordinates as [x, y, z] lists
            fu_image_path: Path to follow-up image volume
            fu_coordinates: List of follow-up coordinates as [x, y, z] lists
            output_path: Path where prediction will be saved
            fu_mask_path: Optional path to follow-up mask for evaluation
            
        Returns:
            Dictionary with same format as predict_case()
            
        Raises:
            ValueError: If coordinate formats are invalid
            RuntimeError: If processing fails
        """
        # Validate coordinates
        self._validate_coordinates(bl_coordinates, fu_coordinates)
        
        # Create temporary JSON files for coordinates
        import tempfile
        import json
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as bl_temp:
            bl_temp_path = bl_temp.name
            bl_clickpoints = {
                "points": [
                    {"name": f"lesion_{i+1}", "point": coord}
                    for i, coord in enumerate(bl_coordinates)
                ]
            }
            json.dump(bl_clickpoints, bl_temp, indent=2)
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as fu_temp:
            fu_temp_path = fu_temp.name
            fu_clickpoints = {
                "points": [
                    {"name": f"lesion_{i+1}", "point": coord}
                    for i, coord in enumerate(fu_coordinates)
                ]
            }
            json.dump(fu_clickpoints, fu_temp, indent=2)
        
        try:
            # Use the file-based method with temporary files
            return self.predict_case(
                bl_image_path=bl_image_path,
                bl_mask_path=bl_mask_path,
                bl_points_path=bl_temp_path,
                fu_image_path=fu_image_path,
                fu_points_path=fu_temp_path,
                output_path=output_path,
                fu_mask_path=fu_mask_path
            )
        finally:
            # Clean up temporary files
            try:
                os.unlink(bl_temp_path)
                os.unlink(fu_temp_path)
            except OSError:
                pass  # Ignore cleanup errors
    
    def clear_cache(self) -> None:
        """
        Clear cached model data to free memory.
        
        Note: This will require reloading the model on next prediction.
        """
        if hasattr(self, 'predictor'):
            # Clear model cache from isolated_inference_simple
            try:
                from .isolated_inference_simple import clear_model_cache
                clear_model_cache()
                print("✓ Model cache cleared")
            except ImportError:
                print("⚠️  Model cache clearing not available")
    
    def _save_intensity_stats(self, tensor: torch.Tensor, name: str, stats_file: str):
        """TEMPORARY DEBUG: Save intensity statistics to file."""
        if tensor is None:
            return
        
        import numpy as np
        
        # Convert to numpy for statistics
        array = tensor.cpu().numpy()
        
        stats = {
            'min': float(np.min(array)),
            'max': float(np.max(array)),
            'mean': float(np.mean(array)),
            'std': float(np.std(array)),
            'median': float(np.median(array)),
            'percentile_1': float(np.percentile(array, 1)),
            'percentile_99': float(np.percentile(array, 99))
        }
        
        with open(stats_file, 'a') as f:
            f.write(f"{name}: {stats}\n")
    
    def _save_debug_full_volume(self, volume_path: str, debug_output_dir: str, method_name: str):
        """TEMPORARY DEBUG: Save full volume prediction for inspection."""
        import shutil
        
        method_dir = os.path.join(debug_output_dir, method_name)
        os.makedirs(method_dir, exist_ok=True)
        
        # Copy the full volume prediction to debug directory
        debug_volume_path = os.path.join(method_dir, "full_volume_prediction.nii.gz")
        shutil.copy2(volume_path, debug_volume_path)
        
        print(f"🔧 Debug: Full volume prediction saved to {debug_volume_path}")
    
    # Removed old two-arg version to avoid signature conflicts

    def _validate_input_files(self, bl_image_path: str, bl_mask_path: str, bl_points_path: str,
                              fu_image_path: str, fu_points_path: str, fu_mask_path: Optional[str]) -> None:
        """Validate that all required input files exist and have valid formats."""
        required_files = [
            (bl_image_path, "baseline image"),
            (bl_mask_path, "baseline mask"),
            (bl_points_path, "baseline clickpoints"),
            (fu_image_path, "follow-up image"),
            (fu_points_path, "follow-up clickpoints")
        ]
        
        # Add optional follow-up mask if provided
        if fu_mask_path:
            required_files.append((fu_mask_path, "follow-up mask"))
        
        # Check file existence
        for file_path, file_type in required_files:
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"{file_type.title()} file not found: {file_path}")
        
        # Validate image file formats
        image_files = [bl_image_path, fu_image_path, bl_mask_path]
        if fu_mask_path:
            image_files.append(fu_mask_path)
        
        for file_path in image_files:
            if not self._is_valid_image_format(file_path):
                raise ValueError(f"Unsupported image format: {file_path}. "
                               f"Supported formats: .nii, .nii.gz, .mha")
        
        # Validate JSON files
        json_files = [bl_points_path, fu_points_path]
        for file_path in json_files:
            if not file_path.lower().endswith('.json'):
                raise ValueError(f"Clickpoints file must be JSON format: {file_path}")
    
    def _validate_output_path(self, output_path: str) -> None:
        """Validate that output path is writable and has valid format."""
        # Check output directory exists and is writable
        output_dir = os.path.dirname(output_path)
        if output_dir and not os.path.exists(output_dir):
            try:
                os.makedirs(output_dir, exist_ok=True)
            except OSError as e:
                raise ValueError(f"Cannot create output directory: {e}")
        
        # Check output format
        if not self._is_valid_image_format(output_path):
            raise ValueError(f"Unsupported output format: {output_path}. "
                           f"Supported formats: .nii, .nii.gz, .mha")
    
    def _validate_coordinates(self, bl_coordinates: List[List[float]], 
                              fu_coordinates: List[List[float]]) -> None:
        """Validate coordinate format and consistency."""
        if not bl_coordinates or not fu_coordinates:
            raise ValueError("Coordinate lists cannot be empty")
        
        if len(bl_coordinates) != len(fu_coordinates):
            raise ValueError(f"Number of baseline coordinates ({len(bl_coordinates)}) "
                           f"must match follow-up coordinates ({len(fu_coordinates)})")
        
        # Validate coordinate format
        for i, coord in enumerate(bl_coordinates):
            if not isinstance(coord, list) or len(coord) != 3:
                raise ValueError(f"Baseline coordinate {i} must be [x, y, z] list, got: {coord}")
            if not all(isinstance(c, (int, float)) for c in coord):
                raise ValueError(f"Baseline coordinate {i} must contain numeric values: {coord}")
        
        for i, coord in enumerate(fu_coordinates):
            if not isinstance(coord, list) or len(coord) != 3:
                raise ValueError(f"Follow-up coordinate {i} must be [x, y, z] list, got: {coord}")
            if not all(isinstance(c, (int, float)) for c in coord):
                raise ValueError(f"Follow-up coordinate {i} must contain numeric values: {coord}")
    
    def _is_valid_image_format(self, file_path: str) -> bool:
        """Check if file has a supported medical image format."""
        file_path_lower = file_path.lower()
        return (file_path_lower.endswith('.nii') or 
                file_path_lower.endswith('.nii.gz') or 
                file_path_lower.endswith('.mha'))
    
    def __repr__(self) -> str:
        return f"LongitudinalInferenceWrapper(model_path='{self.model_path}', voi_size={self.voi_size})"