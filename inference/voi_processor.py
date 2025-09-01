"""
VOI Processing System for Longitudinal Medical Image Analysis

This module provides core data structures and utilities for extracting Volumes of Interest (VOIs)
from complete medical volumes based on lesion clickpoints, and accurately reconstructing 
predictions back to the original volume space.
"""

import json
import os
import numpy as np
import torch
import SimpleITK as sitk
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, Any, Union


def assign_component_ids_by_nearest_clickpoint(
    merged_binary: sitk.Image,
    clickpoints_index_xyz: Dict[int, Tuple[float, float, float]],
) -> sitk.Image:
    """
    Assign a unique lesion id to each connected component in a binary mask by
    choosing the nearest clickpoint (in physical coordinates) to the component's centroid.
    
    Args:
        merged_binary: SimpleITK binary image (0/1) in the full scan geometry.
        clickpoints_index_xyz: Mapping lesion_id -> (x, y, z) voxel indices in the full scan.
        
    Returns:
        SimpleITK image with integer lesion ids assigned to components.
    """
    if merged_binary is None:
        raise ValueError("merged_binary must not be None")
    if not isinstance(merged_binary, sitk.Image):
        raise TypeError("merged_binary must be a SimpleITK.Image")
    if not clickpoints_index_xyz:
        # No clickpoints: return zero image with same geometry
        out = sitk.Image(merged_binary.GetSize(), sitk.sitkUInt8)
        out.CopyInformation(merged_binary)
        return out

    # Ensure binary type
    bin_img = sitk.Cast(merged_binary > 0, sitk.sitkUInt8)
    
    # Connected components on binary mask
    cc = sitk.ConnectedComponent(bin_img)
    
    # Pre-compute physical point positions for all clickpoints
    lesion_id_to_phys = {}
    for lid, idx_xyz in clickpoints_index_xyz.items():
        # Clickpoints are in index coordinates; cast to int indices
        idx = tuple(int(round(v)) for v in idx_xyz)
        try:
            phys = merged_binary.TransformIndexToPhysicalPoint(idx)
        except Exception:
            # If index is out of bounds, skip this clickpoint
            continue
        lesion_id_to_phys[int(lid)] = phys
    
    # If no valid clickpoints after transform, return zeros
    if not lesion_id_to_phys:
        out = sitk.Image(merged_binary.GetSize(), sitk.sitkUInt8)
        out.CopyInformation(merged_binary)
        return out
    
    # Compute centroid per component in physical space
    stats = sitk.LabelShapeStatisticsImageFilter()
    stats.Execute(cc)
    
    out_label = sitk.Image(merged_binary.GetSize(), sitk.sitkUInt16)
    out_label.CopyInformation(merged_binary)
    
    for comp_label in stats.GetLabels():
        centroid_phys = stats.GetCentroid(comp_label)
        
        # Find nearest clickpoint in physical space
        nearest_lid = None
        nearest_dist2 = None
        for lid, phys in lesion_id_to_phys.items():
            dx = centroid_phys[0] - phys[0]
            dy = centroid_phys[1] - phys[1]
            dz = centroid_phys[2] - phys[2]
            d2 = dx * dx + dy * dy + dz * dz
            if nearest_dist2 is None or d2 < nearest_dist2:
                nearest_dist2 = d2
                nearest_lid = lid
        
        if nearest_lid is None:
            continue
        
        # Create binary mask for this component
        comp_mask = sitk.Equal(cc, int(comp_label))
        
        # Paint the component with the chosen lesion id
        painted = sitk.Cast(comp_mask, sitk.sitkUInt16) * int(nearest_lid)
        out_label = sitk.Maximum(out_label, painted)
    
    # Return as 8-bit unless ids exceed 255
    # Detect max to choose safe cast
    arr = sitk.GetArrayFromImage(out_label)
    if np.max(arr) <= 255:
        out_label = sitk.Cast(out_label, sitk.sitkUInt8)
    
    return out_label


@dataclass
class SpatialTransform:
    """Tracks spatial transformation metadata for VOI extraction and reconstruction."""
    original_shape: Tuple[int, int, int]
    voi_bounds: Tuple[slice, slice, slice]
    spacing: Tuple[float, float, float]
    origin: Tuple[float, float, float]
    direction: np.ndarray


@dataclass
class VOISample:
    """Structured container for longitudinal VOI data."""
    baseline_image: torch.Tensor
    baseline_mask: torch.Tensor
    followup_image: torch.Tensor
    followup_mask: Optional[torch.Tensor]
    lesion_id: int
    spatial_transform: SpatialTransform


def parse_clickpoints_json(json_path: str) -> List[Dict[str, Any]]:
    """
    Parse Grand-Challenge JSON format clickpoints.
    
    Args:
        json_path: Path to JSON file containing clickpoints
        
    Returns:
        List of clickpoint dictionaries with 'name' and 'point' keys
        
    Raises:
        FileNotFoundError: If JSON file doesn't exist
        ValueError: If JSON format is invalid
    """
    try:
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        if 'points' not in data:
            raise ValueError(f"Invalid JSON format: missing 'points' key in {json_path}")
        
        clickpoints = []
        for point_data in data['points']:
            if 'name' not in point_data or 'point' not in point_data:
                raise ValueError(f"Invalid point format: missing 'name' or 'point' key")
            
            clickpoints.append({
                'name': point_data['name'],
                'point': point_data['point']  # [x, y, z] in voxel coordinates
            })
        
        return clickpoints
        
    except FileNotFoundError:
        raise FileNotFoundError(f"Clickpoint JSON file not found: {json_path}")
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON format in {json_path}: {e}")


def world_to_voxel_coords(world_point: List[float], image: sitk.Image) -> Tuple[int, int, int]:
    """
    Convert world coordinates to voxel indices with proper SimpleITK↔NumPy axis handling.
    
    Args:
        world_point: [x, y, z] coordinates in world space
        image: SimpleITK image with spatial metadata
        
    Returns:
        Voxel indices as (z, y, x) for NumPy array indexing
        
    Note:
        SimpleITK uses (x, y, z) ordering while NumPy uses (z, y, x).
        This function handles the axis conversion correctly.
    """
    # Convert world coordinates to continuous voxel indices (x, y, z)
    continuous_idx = image.TransformPhysicalPointToContinuousIndex(world_point)
    
    # Round to nearest integer voxel indices
    voxel_idx_xyz = [int(round(idx)) for idx in continuous_idx]
    
    # Convert from SimpleITK (x, y, z) to NumPy (z, y, x) ordering
    voxel_idx_zyx = (voxel_idx_xyz[2], voxel_idx_xyz[1], voxel_idx_xyz[0])
    
    return voxel_idx_zyx


def voxel_to_world_coords(voxel_point: Tuple[int, int, int], image: sitk.Image) -> List[float]:
    """
    Convert voxel indices to world coordinates with proper axis handling.
    
    Args:
        voxel_point: (z, y, x) voxel indices in NumPy ordering
        image: SimpleITK image with spatial metadata
        
    Returns:
        World coordinates as [x, y, z] list
    """
    # Convert from NumPy (z, y, x) to SimpleITK (x, y, z) ordering
    voxel_idx_xyz = [voxel_point[2], voxel_point[1], voxel_point[0]]
    
    # Transform to world coordinates
    world_point = image.TransformIndexToPhysicalPoint(voxel_idx_xyz)
    
    return list(world_point)


def sitk_to_numpy_array(image: sitk.Image) -> np.ndarray:
    """
    Convert SimpleITK image to NumPy array with proper axis handling.
    
    Args:
        image: SimpleITK image
        
    Returns:
        NumPy array with (z, y, x) ordering
        
    Note:
        GetArrayFromImage automatically handles the axis reversal from
        SimpleITK (x, y, z) to NumPy (z, y, x) ordering.
    """
    return sitk.GetArrayFromImage(image)


def numpy_to_sitk_image(array: np.ndarray, reference_image: sitk.Image) -> sitk.Image:
    """
    Convert NumPy array to SimpleITK image with spatial metadata from reference.
    
    Args:
        array: NumPy array with (z, y, x) ordering
        reference_image: SimpleITK image to copy spatial metadata from
        
    Returns:
        SimpleITK image with proper spatial metadata
    """
    image = sitk.GetImageFromArray(array)
    image.SetSpacing(reference_image.GetSpacing())
    image.SetOrigin(reference_image.GetOrigin())
    image.SetDirection(reference_image.GetDirection())
    
    return image


def validate_voxel_bounds(voxel_coords: Tuple[int, int, int], 
                         image_shape: Tuple[int, int, int]) -> bool:
    """
    Validate that voxel coordinates are within image bounds.
    
    Args:
        voxel_coords: (z, y, x) voxel coordinates
        image_shape: (z, y, x) image dimensions
        
    Returns:
        True if coordinates are within bounds, False otherwise
    """
    z, y, x = voxel_coords
    z_max, y_max, x_max = image_shape
    
    return (0 <= z < z_max and 
            0 <= y < y_max and 
            0 <= x < x_max)


def compute_voi_bounds(center_voxel: Tuple[int, int, int],
                      voi_size: Tuple[int, int, int],
                      image_shape: Tuple[int, int, int]) -> Tuple[slice, slice, slice]:
    """
    Compute VOI bounds around center point with boundary handling.
    
    Args:
        center_voxel: (z, y, x) center coordinates
        voi_size: (z, y, x) VOI dimensions
        image_shape: (z, y, x) image dimensions
        
    Returns:
        Tuple of slices for VOI extraction with proper boundary handling
    """
    z_center, y_center, x_center = center_voxel
    z_size, y_size, x_size = voi_size
    z_max, y_max, x_max = image_shape
    
    # Compute half sizes
    z_half, y_half, x_half = z_size // 2, y_size // 2, x_size // 2
    
    # Compute bounds with boundary checking
    z_start = max(0, z_center - z_half)
    z_end = min(z_max, z_center + z_half + (z_size % 2))
    
    y_start = max(0, y_center - y_half)
    y_end = min(y_max, y_center + y_half + (y_size % 2))
    
    x_start = max(0, x_center - x_half)
    x_end = min(x_max, x_center + x_half + (x_size % 2))
    
    return (slice(z_start, z_end), slice(y_start, y_end), slice(x_start, x_end))


def detect_image_format(file_path: str) -> str:
    """
    Detect medical image format from file extension.
    
    Args:
        file_path: Path to medical image file
        
    Returns:
        Format string ('nifti' or 'mha')
        
    Raises:
        ValueError: If format is not supported
    """
    file_path_lower = file_path.lower()
    
    if file_path_lower.endswith(('.nii', '.nii.gz')):
        return 'nifti'
    elif file_path_lower.endswith('.mha'):
        return 'mha'
    else:
        raise ValueError(f"Unsupported image format: {file_path}. "
                        f"Supported formats: .nii, .nii.gz, .mha")


def validate_image_file(file_path: str) -> None:
    """
    Validate that image file exists and has supported format.
    
    Args:
        file_path: Path to medical image file
        
    Raises:
        FileNotFoundError: If file doesn't exist
        ValueError: If format is not supported
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Image file not found: {file_path}")
    
    # This will raise ValueError if format is unsupported
    detect_image_format(file_path)


def load_medical_volume(file_path: str) -> Tuple[sitk.Image, np.ndarray]:
    """
    Load medical volume with full metadata preservation supporting NIfTI and MHA formats.
    
    Args:
        file_path: Path to medical image file (.nii, .nii.gz, or .mha)
        
    Returns:
        Tuple of (SimpleITK image with metadata, NumPy array with (z,y,x) ordering)
        
    Raises:
        FileNotFoundError: If file doesn't exist
        ValueError: If format is not supported or file is corrupted
        RuntimeError: If SimpleITK fails to read the file
    """
    # Validate file existence and format
    validate_image_file(file_path)
    
    try:
        # Load image using SimpleITK with automatic format detection
        sitk_image = sitk.ReadImage(file_path)
        
        # Convert to NumPy array with proper axis ordering (z, y, x)
        numpy_array = sitk_to_numpy_array(sitk_image)
        
        # Validate that we got a 3D volume
        if numpy_array.ndim != 3:
            raise ValueError(f"Expected 3D volume, got {numpy_array.ndim}D array from {file_path}")
        
        return sitk_image, numpy_array
        
    except Exception as e:
        if isinstance(e, (FileNotFoundError, ValueError)):
            raise
        else:
            raise RuntimeError(f"Failed to load medical volume from {file_path}: {e}")


def extract_volume_metadata(sitk_image: sitk.Image) -> Dict[str, Any]:
    """
    Extract comprehensive spatial metadata from SimpleITK image.
    
    Args:
        sitk_image: SimpleITK image with spatial metadata
        
    Returns:
        Dictionary containing all spatial metadata for reconstruction
    """
    return {
        'spacing': sitk_image.GetSpacing(),  # (x, y, z) voxel spacing in mm
        'origin': sitk_image.GetOrigin(),    # (x, y, z) world coordinate origin
        'direction': np.array(sitk_image.GetDirection()).reshape(3, 3),  # 3x3 direction matrix
        'size': sitk_image.GetSize(),        # (x, y, z) image dimensions
        'pixel_type': sitk_image.GetPixelID(),  # SimpleITK pixel type
        'number_of_components': sitk_image.GetNumberOfComponentsPerPixel()
    }


def create_volume_from_array(array: np.ndarray, 
                           metadata: Dict[str, Any]) -> sitk.Image:
    """
    Create SimpleITK image from NumPy array with preserved metadata.
    
    Args:
        array: NumPy array with (z, y, x) ordering
        metadata: Spatial metadata dictionary from extract_volume_metadata
        
    Returns:
        SimpleITK image with full spatial metadata
        
    Raises:
        ValueError: If array dimensions don't match metadata
    """
    # Validate array dimensions match metadata
    expected_shape = (metadata['size'][2], metadata['size'][1], metadata['size'][0])  # z, y, x
    if array.shape != expected_shape:
        raise ValueError(f"Array shape {array.shape} doesn't match metadata size {expected_shape}")
    
    # Create SimpleITK image from array (handles axis conversion automatically)
    sitk_image = sitk.GetImageFromArray(array)
    
    # Set all spatial metadata
    sitk_image.SetSpacing(metadata['spacing'])
    sitk_image.SetOrigin(metadata['origin'])
    sitk_image.SetDirection(metadata['direction'].flatten())
    
    return sitk_image


def save_medical_volume(sitk_image: sitk.Image, 
                       output_path: str, 
                       compress: bool = True) -> None:
    """
    Save SimpleITK image to file with optional compression.
    
    Args:
        sitk_image: SimpleITK image to save
        output_path: Output file path
        compress: Whether to use compression (for .nii.gz format)
        
    Raises:
        ValueError: If output format is not supported
        RuntimeError: If saving fails
    """
    # Validate output format
    detect_image_format(output_path)
    
    try:
        # Configure compression for NIfTI files
        if output_path.lower().endswith('.nii.gz') and compress:
            sitk.WriteImage(sitk_image, output_path, True)  # Use compression
        else:
            sitk.WriteImage(sitk_image, output_path)
            
    except Exception as e:
        raise RuntimeError(f"Failed to save medical volume to {output_path}: {e}")


def tensor_to_sitk_image(tensor: torch.Tensor, spatial_transform: SpatialTransform) -> sitk.Image:
    """
    Convert PyTorch tensor (z,y,x or 1,z,y,x) to SimpleITK image with spatial metadata.
    """
    array = tensor.detach().cpu().numpy()
    if array.ndim == 4 and array.shape[0] == 1:
        array = array[0]
    image = sitk.GetImageFromArray(array)
    image.SetSpacing(tuple(spatial_transform.spacing))
    image.SetOrigin(tuple(spatial_transform.origin))
    image.SetDirection(spatial_transform.direction.flatten())
    return image


def extract_voi_with_padding(volume_array: np.ndarray,
                           center_voxel: Tuple[int, int, int],
                           voi_size: Tuple[int, int, int],
                           padding_value: float = 0.0) -> Tuple[np.ndarray, Tuple[slice, slice, slice]]:
    """
    Extract VOI around center point with padding when extending beyond boundaries.
    
    Args:
        volume_array: Input volume as NumPy array with (z, y, x) ordering
        center_voxel: (z, y, x) center coordinates
        voi_size: (z, y, x) VOI dimensions
        padding_value: Value to use for padding when VOI extends beyond volume
        
    Returns:
        Tuple of (extracted VOI array, actual bounds used for extraction)
        
    Note:
        This function ensures the output VOI always has the requested dimensions,
        padding with the specified value when necessary.
    """
    z_center, y_center, x_center = center_voxel
    z_size, y_size, x_size = voi_size
    z_max, y_max, x_max = volume_array.shape
    
    # Compute half sizes
    z_half, y_half, x_half = z_size // 2, y_size // 2, x_size // 2
    
    # Compute desired bounds (may extend beyond volume)
    z_start_desired = z_center - z_half
    z_end_desired = z_center + z_half + (z_size % 2)
    
    y_start_desired = y_center - y_half
    y_end_desired = y_center + y_half + (y_size % 2)
    
    x_start_desired = x_center - x_half
    x_end_desired = x_center + x_half + (x_size % 2)
    
    # Compute actual bounds within volume
    z_start_actual = max(0, z_start_desired)
    z_end_actual = min(z_max, z_end_desired)
    
    y_start_actual = max(0, y_start_desired)
    y_end_actual = min(y_max, y_end_desired)
    
    x_start_actual = max(0, x_start_desired)
    x_end_actual = min(x_max, x_end_desired)
    
    # Extract the available portion
    extracted_portion = volume_array[z_start_actual:z_end_actual,
                                   y_start_actual:y_end_actual,
                                   x_start_actual:x_end_actual]
    
    # Create output VOI with desired size, filled with padding value
    voi_array = np.full(voi_size, padding_value, dtype=volume_array.dtype)
    
    # Calculate where to place the extracted portion in the output VOI
    z_offset = z_start_actual - z_start_desired
    y_offset = y_start_actual - y_start_desired
    x_offset = x_start_actual - x_start_desired
    
    z_end_offset = z_offset + extracted_portion.shape[0]
    y_end_offset = y_offset + extracted_portion.shape[1]
    x_end_offset = x_offset + extracted_portion.shape[2]
    
    # Place the extracted portion in the output VOI
    voi_array[z_offset:z_end_offset,
              y_offset:y_end_offset,
              x_offset:x_end_offset] = extracted_portion
    
    # Return actual bounds used for tracking spatial transform
    actual_bounds = (slice(z_start_actual, z_end_actual),
                    slice(y_start_actual, y_end_actual),
                    slice(x_start_actual, x_end_actual))
    
    return voi_array, actual_bounds


def extract_voi_around_voxel_point(volume_array: np.ndarray,
                                 sitk_image: sitk.Image,
                                 voxel_point: List[float],
                                 voi_size: Tuple[int, int, int] = (64, 128, 128),
                                 padding_value: float = 0.0) -> Tuple[np.ndarray, SpatialTransform]:
    """
    Extract VOI around voxel coordinates (for MAST data format).
    
    Args:
        volume_array: Input volume as NumPy array with (z, y, x) ordering
        sitk_image: SimpleITK image with spatial metadata
        voxel_point: [x, y, z] coordinates in voxel space (as used in MAST data)
        voi_size: (z, y, x) VOI dimensions (default: 64x128x128)
        padding_value: Value to use for padding when VOI extends beyond volume
        
    Returns:
        Tuple of (extracted VOI array, spatial transform for reconstruction)
        
    Raises:
        ValueError: If voxel point is far outside volume boundaries
        
    Note:
        This function handles MAST-style voxel coordinates which are provided as
        [x, y, z] floats and need to be converted to (z, y, x) integer indices.
    """
    # Convert voxel coordinates from [x, y, z] floats to (z, y, x) integers
    x_voxel = int(round(voxel_point[0]))
    y_voxel = int(round(voxel_point[1]))
    z_voxel = int(round(voxel_point[2]))
    center_voxel = (z_voxel, y_voxel, x_voxel)
    
    # Validate that center point is reasonably close to volume
    image_shape = volume_array.shape
    z_center, y_center, x_center = center_voxel
    z_max, y_max, x_max = image_shape
    
    # Allow some tolerance for points slightly outside volume
    tolerance = max(voi_size) // 2
    if (z_center < -tolerance or z_center >= z_max + tolerance or
        y_center < -tolerance or y_center >= y_max + tolerance or
        x_center < -tolerance or x_center >= x_max + tolerance):
        raise ValueError(f"Voxel point {voxel_point} is too far outside volume boundaries. "
                        f"Center voxel: {center_voxel}, Volume shape: {image_shape}")
    
    # Extract VOI with padding
    voi_array, actual_bounds = extract_voi_with_padding(
        volume_array, center_voxel, voi_size, padding_value
    )

    # Compute VOI origin in world coordinates based on crop start index
    z_slice, y_slice, x_slice = actual_bounds
    x0, y0, z0 = x_slice.start, y_slice.start, z_slice.start

    # Use SimpleITK's built-in transform for a foolproof origin calculation
    voi_origin = sitk_image.TransformIndexToPhysicalPoint((int(x0), int(y0), int(z0)))

    # Create spatial transform for reconstruction
    spatial_transform = SpatialTransform(
        original_shape=image_shape,
        voi_bounds=actual_bounds,
        spacing=sitk_image.GetSpacing(),
        origin=voi_origin,
        direction=np.array(sitk_image.GetDirection()).reshape(3, 3)
    )

    return voi_array, spatial_transform


def extract_voi_around_clickpoint(volume_array: np.ndarray,
                                sitk_image: sitk.Image,
                                world_point: List[float],
                                voi_size: Tuple[int, int, int] = (64, 128, 128),
                                padding_value: float = 0.0) -> Tuple[np.ndarray, SpatialTransform]:
    """
    Extract VOI around clickpoint with configurable dimensions and boundary handling.
    
    Args:
        volume_array: Input volume as NumPy array with (z, y, x) ordering
        sitk_image: SimpleITK image with spatial metadata
        world_point: [x, y, z] coordinates in world space
        voi_size: (z, y, x) VOI dimensions (default: 64x128x128)
        padding_value: Value to use for padding when VOI extends beyond volume
        
    Returns:
        Tuple of (extracted VOI array, spatial transform for reconstruction)
        
    Raises:
        ValueError: If clickpoint is far outside volume boundaries
        
    Note:
        This function handles boundary conditions gracefully by padding with
        the specified value when the VOI extends beyond the volume boundaries.
    """
    # Convert world coordinates to voxel indices
    center_voxel = world_to_voxel_coords(world_point, sitk_image)
    
    # Validate that center point is reasonably close to volume
    image_shape = volume_array.shape
    z_center, y_center, x_center = center_voxel
    z_max, y_max, x_max = image_shape
    
    # Allow some tolerance for points slightly outside volume
    tolerance = max(voi_size) // 2
    if (z_center < -tolerance or z_center >= z_max + tolerance or
        y_center < -tolerance or y_center >= y_max + tolerance or
        x_center < -tolerance or x_center >= x_max + tolerance):
        raise ValueError(f"Clickpoint {world_point} is too far outside volume boundaries. "
                        f"Center voxel: {center_voxel}, Volume shape: {image_shape}")
    
    # Extract VOI with padding
    voi_array, actual_bounds = extract_voi_with_padding(
        volume_array, center_voxel, voi_size, padding_value
    )

    # Compute VOI origin in world coordinates based on crop start index
    z_slice, y_slice, x_slice = actual_bounds
    x0, y0, z0 = x_slice.start, y_slice.start, z_slice.start

    # Use SimpleITK's built-in transform for a foolproof origin calculation
    voi_origin = sitk_image.TransformIndexToPhysicalPoint((int(x0), int(y0), int(z0)))

    # Create spatial transform for reconstruction
    spatial_transform = SpatialTransform(
        original_shape=image_shape,
        voi_bounds=actual_bounds,
        spacing=sitk_image.GetSpacing(),
        origin=voi_origin,
        direction=np.array(sitk_image.GetDirection()).reshape(3, 3)
    )

    return voi_array, spatial_transform


def extract_multiple_vois_from_voxel_points(volume_array: np.ndarray,
                                           sitk_image: sitk.Image,
                                           clickpoints: List[Dict[str, Any]],
                                           voi_size: Tuple[int, int, int] = (64, 128, 128),
                                           padding_value: float = 0.0) -> List[Tuple[str, np.ndarray, SpatialTransform]]:
    """
    Extract multiple VOIs from a volume based on voxel coordinate clickpoints (MAST format).
    
    Args:
        volume_array: Input volume as NumPy array with (z, y, x) ordering
        sitk_image: SimpleITK image with spatial metadata
        clickpoints: List of clickpoint dictionaries with 'name' and 'point' keys (voxel coords)
        voi_size: (z, y, x) VOI dimensions (default: 64x128x128)
        padding_value: Value to use for padding when VOI extends beyond volume
        
    Returns:
        List of tuples (lesion_name, voi_array, spatial_transform)
        
    Note:
        Invalid clickpoints are skipped with a warning message.
        This function expects MAST-style voxel coordinates as [x, y, z] floats.
    """
    extracted_vois = []
    
    for clickpoint in clickpoints:
        lesion_name = clickpoint['name']
        voxel_point = clickpoint['point']  # [x, y, z] in voxel coordinates
        
        try:
            voi_array, spatial_transform = extract_voi_around_voxel_point(
                volume_array, sitk_image, voxel_point, voi_size, padding_value
            )
            
            extracted_vois.append((lesion_name, voi_array, spatial_transform))
            
        except ValueError as e:
            print(f"Warning: Skipping invalid clickpoint '{lesion_name}': {e}")
            continue
    
    return extracted_vois


def extract_multiple_vois(volume_array: np.ndarray,
                         sitk_image: sitk.Image,
                         clickpoints: List[Dict[str, Any]],
                         voi_size: Tuple[int, int, int] = (64, 128, 128),
                         padding_value: float = 0.0) -> List[Tuple[str, np.ndarray, SpatialTransform]]:
    """
    Extract multiple VOIs from a volume based on clickpoints.
    
    Args:
        volume_array: Input volume as NumPy array with (z, y, x) ordering
        sitk_image: SimpleITK image with spatial metadata
        clickpoints: List of clickpoint dictionaries with 'name' and 'point' keys
        voi_size: (z, y, x) VOI dimensions (default: 64x128x128)
        padding_value: Value to use for padding when VOI extends beyond volume
        
    Returns:
        List of tuples (lesion_name, voi_array, spatial_transform)
        
    Note:
        Invalid clickpoints are skipped with a warning message.
    """
    extracted_vois = []
    
    for clickpoint in clickpoints:
        lesion_name = clickpoint['name']
        world_point = clickpoint['point']
        
        try:
            voi_array, spatial_transform = extract_voi_around_clickpoint(
                volume_array, sitk_image, world_point, voi_size, padding_value
            )
            
            extracted_vois.append((lesion_name, voi_array, spatial_transform))
            
        except ValueError as e:
            print(f"Warning: Skipping invalid clickpoint '{lesion_name}': {e}")
            continue
    
    return extracted_vois


def validate_spatial_consistency(transform1: SpatialTransform, 
                                transform2: SpatialTransform,
                                tolerance: float = 1e-6) -> bool:
    """
    Validate that two spatial transforms are consistent for longitudinal analysis.
    
    Args:
        transform1: First spatial transform (e.g., baseline)
        transform2: Second spatial transform (e.g., follow-up)
        tolerance: Numerical tolerance for floating-point comparisons
        
    Returns:
        True if transforms are spatially consistent, False otherwise
        
    Note:
        This function checks that spacing, origin, and direction are consistent
        between longitudinal timepoints, which is critical for accurate analysis.
    """
    # Check spacing consistency
    spacing_diff = np.abs(np.array(transform1.spacing) - np.array(transform2.spacing))
    if np.any(spacing_diff > tolerance):
        return False
    
    # Check direction matrix consistency
    direction_diff = np.abs(transform1.direction - transform2.direction)
    if np.any(direction_diff > tolerance):
        return False
    
    # Origins can differ between timepoints, so we don't check them
    
    return True


class VolumeProcessor:
    """
    Main class for processing complete longitudinal cases and extracting VOI samples.
    
    This class handles the complete workflow from loading volumes and clickpoints
    to generating longitudinal VOI pairs for inference, with robust error handling
    and lesion matching between timepoints.
    """
    
    def __init__(self, voi_size: Tuple[int, int, int] = (64, 128, 128), 
                 output_format: str = 'nii.gz'):
        """
        Initialize VolumeProcessor with configurable parameters.
        
        Args:
            voi_size: (z, y, x) VOI dimensions (default: 64x128x128)
            output_format: Output format for saved volumes ('nii.gz', 'nii', or 'mha')
            
        Raises:
            ValueError: If output format is not supported
        """
        self.voi_size = voi_size
        self.output_format = output_format
        
        # Validate output format
        supported_formats = ['nii.gz', 'nii', 'mha']
        if output_format not in supported_formats:
            raise ValueError(f"Unsupported output format: {output_format}. "
                           f"Supported formats: {supported_formats}")
    
    def process_case(self, bl_image_path: str, bl_mask_path: str, bl_points_path: str,
                    fu_image_path: str, fu_points_path: str, 
                    fu_mask_path: Optional[str] = None) -> List[VOISample]:
        """
        Process a complete longitudinal case and generate VOI samples.
        
        Args:
            bl_image_path: Path to baseline image volume
            bl_mask_path: Path to baseline mask volume
            bl_points_path: Path to baseline clickpoints JSON
            fu_image_path: Path to follow-up image volume
            fu_points_path: Path to follow-up clickpoints JSON
            fu_mask_path: Optional path to follow-up mask volume
            
        Returns:
            List of VOISample objects for matched lesions
            
        Raises:
            FileNotFoundError: If any required file is missing
            ValueError: If file formats are invalid or spatial consistency fails
            RuntimeError: If volume loading fails
            
        Note:
            This method handles lesion matching between baseline and follow-up
            based on lesion names in the clickpoint JSON files. Unmatched lesions
            are reported as warnings but don't stop processing.
        """
        # Load baseline volumes and clickpoints
        print(f"Loading baseline image: {bl_image_path}")
        bl_image_sitk, bl_image_array = load_medical_volume(bl_image_path)
        
        print(f"Loading baseline mask: {bl_mask_path}")
        bl_mask_sitk, bl_mask_array = load_medical_volume(bl_mask_path)
        
        print(f"Loading baseline clickpoints: {bl_points_path}")
        bl_clickpoints = parse_clickpoints_json(bl_points_path)
        
        # Load follow-up volumes and clickpoints
        print(f"Loading follow-up image: {fu_image_path}")
        fu_image_sitk, fu_image_array = load_medical_volume(fu_image_path)
        
        print(f"Loading follow-up clickpoints: {fu_points_path}")
        fu_clickpoints = parse_clickpoints_json(fu_points_path)
        
        # Load follow-up mask if provided
        fu_mask_sitk, fu_mask_array = None, None
        if fu_mask_path:
            print(f"Loading follow-up mask: {fu_mask_path}")
            fu_mask_sitk, fu_mask_array = load_medical_volume(fu_mask_path)
        
        # Validate spatial consistency between baseline and follow-up images
        bl_metadata = extract_volume_metadata(bl_image_sitk)
        fu_metadata = extract_volume_metadata(fu_image_sitk)
        
        # Create dummy spatial transforms for consistency check
        bl_transform = SpatialTransform(
            original_shape=bl_image_array.shape,
            voi_bounds=(slice(0, 1), slice(0, 1), slice(0, 1)),  # Dummy bounds
            spacing=bl_metadata['spacing'],
            origin=bl_metadata['origin'],
            direction=bl_metadata['direction']
        )
        
        fu_transform = SpatialTransform(
            original_shape=fu_image_array.shape,
            voi_bounds=(slice(0, 1), slice(0, 1), slice(0, 1)),  # Dummy bounds
            spacing=fu_metadata['spacing'],
            origin=fu_metadata['origin'],
            direction=fu_metadata['direction']
        )
        
        if not validate_spatial_consistency(bl_transform, fu_transform):
            print("Warning: Spatial inconsistency detected between baseline and follow-up volumes. "
                  "This may affect longitudinal analysis accuracy.")
        
        # Match lesions between baseline and follow-up
        matched_lesions = self._match_lesions(bl_clickpoints, fu_clickpoints)
        
        if not matched_lesions:
            print("Warning: No matching lesions found between baseline and follow-up timepoints.")
            return []
        
        print(f"Found {len(matched_lesions)} matching lesions for processing.")
        
        # Generate VOI samples for matched lesions
        voi_samples = []
        
        for lesion_id, (bl_point, fu_point) in matched_lesions.items():
            try:
                # Extract baseline VOIs
                bl_image_voi, bl_image_transform = self._extract_voi_from_point(
                    bl_image_array, bl_image_sitk, bl_point
                )
                bl_mask_voi, bl_mask_transform = self._extract_voi_from_point(
                    bl_mask_array, bl_mask_sitk, bl_point
                )
                
                # Extract follow-up image VOI
                fu_image_voi, fu_image_transform = self._extract_voi_from_point(
                    fu_image_array, fu_image_sitk, fu_point
                )
                
                # Extract follow-up mask VOI if available
                fu_mask_voi = None
                if fu_mask_array is not None:
                    fu_mask_voi, _ = self._extract_voi_from_point(
                        fu_mask_array, fu_mask_sitk, fu_point
                    )
                    # Convert to tensor if available
                    fu_mask_voi = torch.from_numpy(fu_mask_voi).float() if fu_mask_voi is not None else None
                
                # Convert arrays to tensors
                bl_image_tensor = torch.from_numpy(bl_image_voi).float()
                bl_mask_tensor = torch.from_numpy(bl_mask_voi).float()
                fu_image_tensor = torch.from_numpy(fu_image_voi).float()
                
                # Create VOI sample
                voi_sample = VOISample(
                    baseline_image=bl_image_tensor,
                    baseline_mask=bl_mask_tensor,
                    followup_image=fu_image_tensor,
                    followup_mask=fu_mask_voi,
                    lesion_id=lesion_id,
                    spatial_transform=fu_image_transform  # Use follow-up transform for reconstruction
                )
                
                voi_samples.append(voi_sample)
                print(f"Successfully processed lesion '{lesion_id}'")
                
            except ValueError as e:
                print(f"Warning: Skipping lesion '{lesion_id}' due to invalid clickpoint: {e}")
                continue
            except Exception as e:
                print(f"Warning: Failed to process lesion '{lesion_id}': {e}")
                continue
        
        print(f"Successfully generated {len(voi_samples)} VOI samples from {len(matched_lesions)} matched lesions.")
        return voi_samples
    
    def _match_lesions(self, bl_clickpoints: List[Dict[str, Any]], 
                      fu_clickpoints: List[Dict[str, Any]]) -> Dict[str, Tuple[List[float], List[float]]]:
        """
        Match lesions between baseline and follow-up based on lesion names.
        
        Args:
            bl_clickpoints: Baseline clickpoints with 'name' and 'point' keys
            fu_clickpoints: Follow-up clickpoints with 'name' and 'point' keys
            
        Returns:
            Dictionary mapping lesion names to (baseline_point, followup_point) tuples
            
        Note:
            This method reports warnings for unmatched lesions but continues processing
            with the lesions that do have matches.
        """
        # Create lookup dictionaries
        bl_lookup = {point['name']: point['point'] for point in bl_clickpoints}
        fu_lookup = {point['name']: point['point'] for point in fu_clickpoints}
        
        # Find matching lesions
        matched_lesions = {}
        bl_names = set(bl_lookup.keys())
        fu_names = set(fu_lookup.keys())
        
        # Find intersection of lesion names
        common_names = bl_names.intersection(fu_names)
        
        for name in common_names:
            matched_lesions[name] = (bl_lookup[name], fu_lookup[name])
        
        # Report unmatched lesions as warnings
        bl_only = bl_names - fu_names
        fu_only = fu_names - bl_names
        
        if bl_only:
            print(f"Warning: Baseline lesions without follow-up correspondence: {sorted(bl_only)}")
        
        if fu_only:
            print(f"Warning: Follow-up lesions without baseline correspondence: {sorted(fu_only)}")
        
        return matched_lesions
    
    def _extract_voi_from_point(self, volume_array: np.ndarray, 
                               sitk_image: sitk.Image,
                               point: List[float]) -> Tuple[np.ndarray, SpatialTransform]:
        """
        Extract VOI from a point assuming voxel coordinates [x, y, z].
        
        Args:
            volume_array: Volume as NumPy array with (z, y, x) ordering
            sitk_image: SimpleITK image with spatial metadata
            point: Point coordinates as [x, y, z] voxel indices
            
        Returns:
            Tuple of (VOI array, spatial transform)
        """
        return extract_voi_around_voxel_point(
            volume_array, sitk_image, point, self.voi_size
        )
    
    def reconstruct_predictions(self, voi_predictions: List[Tuple[torch.Tensor, SpatialTransform]], 
                               reference_volume_path: str,
                               output_path: Optional[str] = None) -> sitk.Image:
        """
        Robust reconstruction using SimpleITK Resample in physical space.
        """
        if not voi_predictions:
            raise ValueError("No VOI predictions provided for reconstruction")

        # Load reference volume
        print(f"Loading reference volume for reconstruction: {reference_volume_path}")
        reference_sitk, _ = load_medical_volume(reference_volume_path)

        # Initialize an empty label image in reference geometry
        accum = sitk.Image(reference_sitk.GetSize(), sitk.sitkUInt8)
        accum.CopyInformation(reference_sitk)

        # Prepare a resampler
        resampler = sitk.ResampleImageFilter()
        resampler.SetReferenceImage(reference_sitk)
        resampler.SetTransform(sitk.Transform())
        resampler.SetInterpolator(sitk.sitkNearestNeighbor)
        resampler.SetDefaultPixelValue(0)
        
        for i, (prediction_tensor, spatial_transform) in enumerate(voi_predictions):
            try:
                print(f"Merging VOI prediction {i+1}/{len(voi_predictions)}")
                # Convert tensor to numpy
                pred_np = prediction_tensor.detach().cpu().numpy() if isinstance(prediction_tensor, torch.Tensor) else prediction_tensor
                # Ensure (z,y,x) ordering matching self.voi_size
                if pred_np.shape != self.voi_size:
                    perms = [
                        (2, 0, 1),
                        (2, 1, 0),
                        (0, 1, 2),
                        (1, 2, 0),
                        (1, 0, 2),
                        (0, 2, 1),
                    ]
                    for p in perms:
                        if tuple(pred_np.transpose(p).shape) == self.voi_size:
                            pred_np = pred_np.transpose(p)
                            break
                # Binarize to uint8
                pred_np = (pred_np > 0).astype(np.uint8)
                # Create a VOI-space image with correct metadata
                pred_sitk = sitk.GetImageFromArray(pred_np)
                pred_sitk.SetSpacing(tuple(spatial_transform.spacing))
                pred_sitk.SetOrigin(tuple(spatial_transform.origin))
                pred_sitk.SetDirection(spatial_transform.direction.flatten())
                # Resample into reference geometry and accumulate
                pred_ref = resampler.Execute(pred_sitk)
                accum = sitk.Maximum(accum, pred_ref)
            except Exception as e:
                print(f"Warning: Failed to merge VOI prediction {i+1}: {e}")
                continue

        if output_path:
            print(f"Saving reconstructed volume to: {output_path}")
            save_medical_volume(accum, output_path, compress=True)

        return accum
    
    def _load_clickpoints(self, points_path: str) -> List[Dict[str, Any]]:
        """
        Load clickpoints from JSON file.
        
        Args:
            points_path: Path to clickpoints JSON file
            
        Returns:
            List of clickpoint dictionaries
        """
        return parse_clickpoints_json(points_path)
    
    def _initialize_output_volume(self, reference_image: sitk.Image) -> np.ndarray:
        """
        Create output volume initialization with identical spatial characteristics.
        
        Args:
            reference_image: SimpleITK image to copy spatial characteristics from
            
        Returns:
            NumPy array initialized with zeros, matching reference volume dimensions
            
        Note:
            This method ensures the output volume has exactly the same dimensions
            and will inherit the same spatial metadata when converted back to SimpleITK.
        """
        # Get reference volume as NumPy array to determine shape
        reference_array = sitk_to_numpy_array(reference_image)
        
        # Initialize output volume with zeros, matching reference shape and dtype
        output_volume = np.zeros_like(reference_array, dtype=np.float32)
        
        print(f"Initialized output volume with shape: {output_volume.shape}")
        return output_volume
    
    def _merge_voi_prediction(self, output_volume: np.ndarray, 
                             prediction_tensor: torch.Tensor,
                             spatial_transform: SpatialTransform) -> None:
        """
        Add VOI prediction merging with overlap handling using inverse spatial transformation.
        
        Args:
            output_volume: Output volume array to merge prediction into
            prediction_tensor: VOI prediction as PyTorch tensor
            spatial_transform: Spatial transform containing inverse mapping information
            
        Raises:
            ValueError: If prediction dimensions don't match expected VOI size
            RuntimeError: If spatial transformation fails
            
        Note:
            This method uses the stored spatial transform to map VOI predictions back
            to their exact original locations in the full volume space. Overlapping
            predictions are handled by taking the maximum value at each voxel.
        """
        # Convert prediction tensor to NumPy array
        if isinstance(prediction_tensor, torch.Tensor):
            prediction_array = prediction_tensor.detach().cpu().numpy()
        else:
            prediction_array = prediction_tensor

        # Ensure prediction array has (z, y, x) ordering matching self.voi_size
        if prediction_array.shape != self.voi_size:
            # Try common permutations to match target shape
            # Prefer mapping for common (y, x, z) -> (z, y, x)
            perms = [
                (2, 0, 1),  # (y,x,z)/(H,W,D) -> (z,y,x)
                (2, 1, 0),
                (0, 1, 2),  # already z,y,x
                (1, 2, 0),
                (1, 0, 2),
                (0, 2, 1),
            ]
            reordered = None
            for p in perms:
                if tuple(prediction_array.transpose(p).shape) == self.voi_size:
                    reordered = prediction_array.transpose(p)
                    break
            if reordered is None:
                raise ValueError(
                    f"Prediction shape {prediction_array.shape} doesn't match expected VOI size {self.voi_size}"
                )
            prediction_array = reordered
        
        # Validate output volume dimensions match spatial transform
        if output_volume.shape != spatial_transform.original_shape:
            raise ValueError(f"Output volume shape {output_volume.shape} doesn't match "
                           f"spatial transform original shape {spatial_transform.original_shape}")
        
        # Apply inverse spatial transformation to map VOI back to volume space
        try:
            self._apply_inverse_transform(output_volume, prediction_array, spatial_transform)
            
        except Exception as e:
            raise RuntimeError(f"Failed to apply inverse spatial transformation: {e}")
    
    def _apply_inverse_transform(self, output_volume: np.ndarray,
                                prediction_array: np.ndarray,
                                spatial_transform: SpatialTransform) -> None:
        """
        Implement inverse spatial transformation for VOI-to-volume mapping.
        
        Args:
            output_volume: Full volume array to place prediction into
            prediction_array: VOI prediction array to be mapped back
            spatial_transform: Contains the original bounds where VOI was extracted
            
        Note:
            This method maps the VOI prediction back to its exact original location
            using the stored bounds from the spatial transform. For overlapping regions,
            the maximum value is taken to handle multiple lesion predictions.
        """
        # Extract the bounds where this VOI was originally located
        z_slice, y_slice, x_slice = spatial_transform.voi_bounds
        
        # Get the actual extracted region dimensions
        extracted_z_size = z_slice.stop - z_slice.start
        extracted_y_size = y_slice.stop - y_slice.start
        extracted_x_size = x_slice.stop - x_slice.start
        
        # The prediction might be larger than the extracted region due to padding
        # We need to extract the corresponding portion from the prediction
        
        # Calculate the offset within the VOI where the actual data starts
        # This accounts for padding that was added during extraction
        voi_z_size, voi_y_size, voi_x_size = self.voi_size
        
        # Calculate padding offsets (how much padding was added on each side)
        z_pad_start = max(0, (voi_z_size - extracted_z_size) // 2)
        y_pad_start = max(0, (voi_y_size - extracted_y_size) // 2)
        x_pad_start = max(0, (voi_x_size - extracted_x_size) // 2)
        
        # Extract the relevant portion from the prediction that corresponds to actual volume data
        z_end = z_pad_start + extracted_z_size
        y_end = y_pad_start + extracted_y_size
        x_end = x_pad_start + extracted_x_size
        
        relevant_prediction = prediction_array[z_pad_start:z_end,
                                             y_pad_start:y_end,
                                             x_pad_start:x_end]
        
        # Ensure the extracted prediction matches the original bounds exactly
        if relevant_prediction.shape != (extracted_z_size, extracted_y_size, extracted_x_size):
            # If shapes don't match exactly, resize the relevant portion
            # This handles edge cases where padding calculations are slightly off
            relevant_prediction = relevant_prediction[:extracted_z_size,
                                                    :extracted_y_size,
                                                    :extracted_x_size]
        
        # Place the prediction back into the output volume at the original location
        # Use maximum operation to handle overlapping predictions (lesions can merge)
        current_region = output_volume[z_slice, y_slice, x_slice]
        output_volume[z_slice, y_slice, x_slice] = np.maximum(current_region, relevant_prediction)
    
    def reconstruct_case_predictions(self, voi_samples: List[VOISample],
                                   predictions: List[torch.Tensor],
                                   reference_volume_path: str,
                                   output_path: Optional[str] = None,
                                   fu_points_path: Optional[str] = None) -> sitk.Image:
        """
        Convenience method to reconstruct predictions for a complete case with lesion ID assignment.
        
        Args:
            voi_samples: List of VOISample objects from process_case
            predictions: List of prediction tensors corresponding to voi_samples
            reference_volume_path: Path to reference volume for spatial characteristics
            output_path: Optional path to save reconstructed volume
            fu_points_path: Optional path to follow-up clickpoints for ID assignment
            
        Returns:
            SimpleITK image with reconstructed predictions and proper lesion IDs
            
        Raises:
            ValueError: If number of predictions doesn't match number of VOI samples
            
        Note:
            This method provides a convenient interface for reconstructing predictions
            from a complete case processing workflow, ensuring perfect spatial alignment
            and proper lesion ID assignment based on nearest clickpoints.
        """
        if len(predictions) != len(voi_samples):
            raise ValueError(f"Number of predictions ({len(predictions)}) doesn't match "
                           f"number of VOI samples ({len(voi_samples)})")
        
        # Combine predictions with their spatial transforms
        voi_predictions = [(pred, sample.spatial_transform) 
                          for pred, sample in zip(predictions, voi_samples)]
        
        # Use the main reconstruction method to get binary prediction
        binary_prediction = self.reconstruct_predictions(voi_predictions, reference_volume_path, None)
        
        # Apply lesion ID assignment if clickpoints are provided
        if fu_points_path and os.path.exists(fu_points_path):
            try:
                # Load follow-up clickpoints
                fu_clickpoints = self._load_clickpoints(fu_points_path)
                
                # Convert clickpoints to index coordinates for ID assignment
                clickpoints_index_xyz = {}
                reference_sitk, _ = load_medical_volume(reference_volume_path)
                
                for clickpoint in fu_clickpoints:
                    lesion_id = int(clickpoint['name'])
                    # Points are voxel coordinates [x, y, z]
                    try:
                        vx = tuple(int(round(v)) for v in clickpoint['point'])
                        clickpoints_index_xyz[lesion_id] = vx
                    except Exception:
                        print(f"Warning: Invalid voxel clickpoint for lesion {lesion_id}")
                        continue
                
                # Assign lesion IDs to connected components
                if clickpoints_index_xyz:
                    print(f"Assigning lesion IDs to {len(clickpoints_index_xyz)} components...")
                    labeled_prediction = assign_component_ids_by_nearest_clickpoint(
                        binary_prediction, clickpoints_index_xyz
                    )
                else:
                    print("Warning: No valid clickpoints found for ID assignment, using binary prediction")
                    labeled_prediction = binary_prediction
                    
            except Exception as e:
                print(f"Warning: Failed to assign lesion IDs: {e}")
                print("Using binary prediction without ID assignment")
                labeled_prediction = binary_prediction
        else:
            # No clickpoints provided, use binary prediction
            labeled_prediction = binary_prediction
        
        # Save if output path is provided
        if output_path:
            print(f"Saving reconstructed volume to: {output_path}")
            save_medical_volume(labeled_prediction, output_path, compress=True)
        
        return labeled_prediction