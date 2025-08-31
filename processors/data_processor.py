"""
Simplified data processor for Grand Challenge inputs.
Replaces the complex VOIExtractor with simple file discovery and data preparation.
"""

import json
import os
import tempfile
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import SimpleITK as sitk

# Set up logging for error handling
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


@dataclass
class CaseData:
    """Data structure to hold file paths for each scan type."""
    scan_type: str  # 'primary' or 'secondary'
    bl_image_path: Optional[Path]
    fu_image_path: Path
    bl_mask_path: Optional[Path]
    bl_clickpoints: Optional[Dict[int, List[float]]]
    fu_clickpoints: Dict[int, List[float]]
    # Flags to track if fallback files were created
    created_fallback_mask: bool = False
    created_fallback_clickpoints: bool = False


class DataProcessor:
    """
    Simplified data processor that discovers available files and prepares file paths
    for the Longitudinal Inference Wrapper API.
    """
    
    def __init__(self, input_root: Path):
        """
        Initialize the DataProcessor.
        
        Args:
            input_root: Root path of the data (/input on GC)
        """
        self.input_root = Path(input_root)
    
    def prepare_cases(self) -> List[CaseData]:
        """
        Parse GC input structure and return case data for available scans.
        Handles missing file scenarios and prepares fallback paths.
        
        Returns:
            List of CaseData objects for each available scan (primary/secondary)
        """
        # Find all image files and clickpoint JSON files
        images = self._find_images()
        primary_bl_clicks, primary_fu_clicks, secondary_bl_clicks, secondary_fu_clicks = self._parse_clickpoints()
        
        cases = []
        
        # Process primary scan if follow-up image exists
        if images.get('primary-followup-ct') is not None:
            case = self._prepare_case_data(
                scan_type='primary',
                bl_image_path=images.get('primary-baseline-ct'),
                fu_image_path=images.get('primary-followup-ct'),
                bl_mask_path=images.get('primary-baseline-ct-tumor-lesion-seg'),
                bl_clickpoints=primary_bl_clicks,
                fu_clickpoints=primary_fu_clicks
            )
            if case:
                cases.append(case)
        
        # Process secondary scan if follow-up image exists
        if images.get('secondary-followup-ct') is not None:
            case = self._prepare_case_data(
                scan_type='secondary',
                bl_image_path=images.get('secondary-baseline-ct'),
                fu_image_path=images.get('secondary-followup-ct'),
                bl_mask_path=images.get('secondary-baseline-ct-tumor-lesion-seg'),
                bl_clickpoints=secondary_bl_clicks,
                fu_clickpoints=secondary_fu_clicks
            )
            if case:
                cases.append(case)
        
        return cases
    
    def _find_images(self) -> Dict[str, Path]:
        """
        Find image files in input/images/ subfolders.
        
        Returns:
            Dict mapping subfolder names to image paths
        """
        images_dir = self.input_root / "images"
        image_dict = {}
        
        if not images_dir.exists():
            return image_dict
        
        # Walk through all subdirectories in the images directory
        for subdir in images_dir.glob("*"):
            if subdir.is_dir():
                subfolder_name = subdir.name
                # Find the first image file in this subdirectory
                for ext in ["*.mha", "*.nii", "*.nii.gz"]:
                    for img_path in subdir.glob(ext):
                        image_dict[subfolder_name] = img_path
                        break
                    if subfolder_name in image_dict:
                        break
        
        return image_dict
    
    def _parse_clickpoints(self) -> Tuple[Optional[Dict[int, List[float]]], 
                                        Optional[Dict[int, List[float]]], 
                                        Optional[Dict[int, List[float]]], 
                                        Optional[Dict[int, List[float]]]]:
        """
        Parse clickpoint JSON files in /input/ directory.
        
        Returns:
            Tuple of (primary_bl_points, primary_fu_points, 
                     secondary_bl_points, secondary_fu_points)
            Each element is either None or a dict mapping lesion_id to [x,y,z] coordinates
        """
        json_files = list(self.input_root.glob("*.json"))
        
        def get_clickpoints(pattern: str) -> Optional[Dict[int, List[float]]]:
            """Extract clickpoints from JSON files matching the pattern."""
            matching_files = [f for f in json_files if pattern in f.name.lower()]
            if not matching_files:
                return None
            
            clickpoints = {}
            for json_file in matching_files:
                try:
                    with open(json_file, 'r') as f:
                        data = json.load(f)
                    
                    for point in data.get("points", []):
                        point_name = point.get("name", "")
                        # Extract lesion_id from point name (format: just the number as string)
                        try:
                            lesion_id = int(point_name)
                            # Extract coordinates
                            coords = point.get("point", [])
                            if len(coords) == 3:
                                clickpoints[lesion_id] = coords
                        except ValueError:
                            # Skip points that don't have numeric names
                            continue
                                
                except Exception as e:
                    print(f"Warning: Error parsing JSON file {json_file}: {str(e)}")
            
            return clickpoints if clickpoints else None
        
        # Parse each type of clickpoint file
        primary_bl_clicks = get_clickpoints("primary-baseline")
        primary_fu_clicks = get_clickpoints("primary-followup")
        secondary_bl_clicks = get_clickpoints("secondary-baseline")
        secondary_fu_clicks = get_clickpoints("secondary-followup")
        
        return primary_bl_clicks, primary_fu_clicks, secondary_bl_clicks, secondary_fu_clicks
    
    def _prepare_case_data(self, scan_type: str, bl_image_path: Optional[Path], 
                          fu_image_path: Path, bl_mask_path: Optional[Path],
                          bl_clickpoints: Optional[Dict[int, List[float]]], 
                          fu_clickpoints: Optional[Dict[int, List[float]]]) -> Optional[CaseData]:
        """
        Prepare case data with fallback handling for missing files.
        
        Args:
            scan_type: 'primary' or 'secondary'
            bl_image_path: Path to baseline image (can be None)
            fu_image_path: Path to follow-up image (required)
            bl_mask_path: Path to baseline mask (can be None)
            bl_clickpoints: Baseline clickpoints (can be None)
            fu_clickpoints: Follow-up clickpoints (can be None)
            
        Returns:
            CaseData object with fallback files created as needed, or None if no follow-up clickpoints
        """
        # Skip case if no follow-up clickpoints available
        if not fu_clickpoints:
            print(f"Warning: {scan_type} scan has no follow-up clickpoints, skipping")
            return None
        
        created_fallback_mask = False
        created_fallback_clickpoints = False
        
        # Handle missing baseline image - use follow-up image as baseline
        if bl_image_path is None:
            print(f"Warning: {scan_type} baseline image missing; using follow-up image as baseline")
            bl_image_path = fu_image_path
        
        # Handle missing baseline mask - create zero mask matching baseline image geometry
        if bl_mask_path is None:
            print(f"Warning: {scan_type} baseline mask missing; creating zero baseline mask")
            bl_mask_path = self._create_zero_mask(bl_image_path)
            created_fallback_mask = True
        
        # Handle missing baseline clickpoints - use follow-up clickpoints as fallback
        if bl_clickpoints is None:
            print(f"Warning: {scan_type} baseline clickpoints missing; using follow-up clickpoints as baseline")
            bl_clickpoints = fu_clickpoints
            created_fallback_clickpoints = True
        
        return CaseData(
            scan_type=scan_type,
            bl_image_path=bl_image_path,
            fu_image_path=fu_image_path,
            bl_mask_path=bl_mask_path,
            bl_clickpoints=bl_clickpoints,
            fu_clickpoints=fu_clickpoints,
            created_fallback_mask=created_fallback_mask,
            created_fallback_clickpoints=created_fallback_clickpoints
        )
    
    def _create_zero_mask(self, reference_image_path: Path) -> Path:
        """
        Create a zero mask file matching the geometry of the reference image.
        Implements comprehensive error handling for image I/O operations.
        
        Args:
            reference_image_path: Path to the reference image
            
        Returns:
            Path to the created zero mask file
            
        Raises:
            FileNotFoundError: If reference image doesn't exist
            RuntimeError: If image reading or mask creation fails
            PermissionError: If cannot write to temporary directory
        """
        try:
            # Validate reference image exists
            if not reference_image_path.exists():
                error_msg = f"Reference image not found: {reference_image_path}"
                logging.error(error_msg)
                raise FileNotFoundError(error_msg)
            
            # Read the reference image to get its geometry
            try:
                reference_image = sitk.ReadImage(str(reference_image_path))
                logging.info(f"Successfully read reference image: {reference_image_path}")
            except Exception as e:
                error_msg = f"Failed to read reference image {reference_image_path}: {str(e)}"
                logging.error(error_msg)
                raise RuntimeError(error_msg) from e
            
            # Create zero mask with same geometry
            try:
                zero_mask = sitk.Image(reference_image.GetSize(), sitk.sitkUInt8)
                zero_mask.SetSpacing(reference_image.GetSpacing())
                zero_mask.SetOrigin(reference_image.GetOrigin())
                zero_mask.SetDirection(reference_image.GetDirection())
                logging.info(f"Created zero mask with size: {reference_image.GetSize()}")
            except Exception as e:
                error_msg = f"Failed to create zero mask: {str(e)}"
                logging.error(error_msg)
                raise RuntimeError(error_msg) from e
            
            # Create temporary file for the zero mask
            try:
                temp_dir = Path(tempfile.gettempdir())
                temp_mask_path = temp_dir / f"zero_mask_{reference_image_path.stem}.mha"
                
                # Ensure we can write to the temporary directory
                if not os.access(temp_dir, os.W_OK):
                    error_msg = f"Cannot write to temporary directory: {temp_dir}"
                    logging.error(error_msg)
                    raise PermissionError(error_msg)
                
                logging.info(f"Creating zero mask at: {temp_mask_path}")
            except Exception as e:
                error_msg = f"Failed to prepare temporary file path: {str(e)}"
                logging.error(error_msg)
                raise RuntimeError(error_msg) from e
            
            # Write the zero mask
            try:
                sitk.WriteImage(zero_mask, str(temp_mask_path))
                
                # Validate that the file was written successfully
                if not temp_mask_path.exists():
                    error_msg = f"Zero mask file was not created: {temp_mask_path}"
                    logging.error(error_msg)
                    raise RuntimeError(error_msg)
                
                # Check file size
                file_size = temp_mask_path.stat().st_size
                if file_size == 0:
                    error_msg = f"Zero mask file is empty: {temp_mask_path}"
                    logging.error(error_msg)
                    raise RuntimeError(error_msg)
                
                logging.info(f"Successfully created zero mask: {temp_mask_path} ({file_size} bytes)")
                return temp_mask_path
                
            except Exception as e:
                error_msg = f"Failed to write zero mask to {temp_mask_path}: {str(e)}"
                logging.error(error_msg)
                raise RuntimeError(error_msg) from e
            
        except Exception as e:
            error_msg = f"Error creating zero mask for {reference_image_path}: {str(e)}"
            print(f"Error: {error_msg}")
            logging.error(error_msg)
            raise