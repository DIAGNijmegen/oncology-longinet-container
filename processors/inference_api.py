"""
InferenceAPI - Simplified inference processor using LongitudinalInferenceWrapper.
Replaces the complex InferenceProcessor with simple wrapper calls.
"""

import os
import uuid
import logging
from pathlib import Path
from typing import List, Optional
from dataclasses import dataclass

from inference.longitudinal_inference_wrapper import LongitudinalInferenceWrapper
from processors.data_processor import CaseData

# Set up logging for error handling
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


class InferenceAPI:
    """
    Simplified inference API that uses LongitudinalInferenceWrapper for processing.
    Handles initialization, case processing, and output file placement for Grand Challenge.
    """
    
    def __init__(self, model_path: Path, output_root: Path, voi_size: tuple = (64, 128, 128)):
        """
        Initialize the InferenceAPI with LongitudinalInferenceWrapper.
        
        Args:
            model_path: Path to the trained model file
            output_root: Root path for Grand Challenge outputs (/output/images/)
            voi_size: VOI dimensions as (z, y, x) tuple (uses wrapper default if not specified)
        """
        self.model_path = Path(model_path)
        self.output_root = Path(output_root)
        self.voi_size = voi_size
        
        # Create output directory structure for Grand Challenge
        self.output_root.mkdir(parents=True, exist_ok=True)
        
        # Initialize the wrapper - let it use its own default VOI size
        print(f"Initializing LongitudinalInferenceWrapper with model: {self.model_path}")
        try:
            self.wrapper = LongitudinalInferenceWrapper(
                model_path=str(self.model_path)
            )
            logging.info(f"Successfully initialized LongitudinalInferenceWrapper with model: {self.model_path}")
        except FileNotFoundError as e:
            error_msg = f"Model file not found: {self.model_path}"
            logging.error(error_msg)
            raise FileNotFoundError(error_msg) from e
        except ImportError as e:
            error_msg = f"Failed to import LongitudinalInferenceWrapper: {str(e)}"
            logging.error(error_msg)
            raise ImportError(error_msg) from e
        except Exception as e:
            error_msg = f"Failed to initialize LongitudinalInferenceWrapper: {str(e)}"
            logging.error(error_msg)
            raise RuntimeError(error_msg) from e
        
        # Validate Grand Challenge output structure
        self._validate_gc_output_structure()
        
        print(f"✓ InferenceAPI initialized successfully")
        print(f"  Model: {self.model_path}")
        print(f"  Output root: {self.output_root}")
        print(f"  VOI size: Using wrapper default (64, 128, 128)")
    
    def process_cases(self, cases: List[CaseData]) -> None:
        """
        Process all cases using the wrapper API.
        Implements comprehensive error handling to ensure pipeline continues if one scan fails.
        
        Args:
            cases: List of CaseData objects for each available scan
        """
        if not cases:
            print("No cases to process")
            logging.info("No cases provided for processing")
            return
        
        print(f"\n=== Processing {len(cases)} cases with InferenceAPI ===")
        logging.info(f"Starting processing of {len(cases)} cases")
        
        successful_cases = 0
        failed_cases = 0
        
        for i, case in enumerate(cases, 1):
            print(f"\nProcessing case {i}/{len(cases)}: {case.scan_type} scan")
            logging.info(f"Processing case {i}/{len(cases)}: {case.scan_type} scan")
            
            try:
                self._process_single_case(case)
                print(f"✓ {case.scan_type} scan processed successfully")
                logging.info(f"Successfully processed {case.scan_type} scan")
                successful_cases += 1
                
            except FileNotFoundError as e:
                error_msg = f"Missing required file for {case.scan_type} scan: {str(e)}"
                print(f"✗ {error_msg}")
                logging.error(error_msg)
                failed_cases += 1
                # Continue processing other cases
                continue
                
            except PermissionError as e:
                error_msg = f"Permission denied for {case.scan_type} scan: {str(e)}"
                print(f"✗ {error_msg}")
                logging.error(error_msg)
                failed_cases += 1
                # Continue processing other cases
                continue
                
            except RuntimeError as e:
                error_msg = f"Runtime error processing {case.scan_type} scan: {str(e)}"
                print(f"✗ {error_msg}")
                logging.error(error_msg)
                failed_cases += 1
                # Continue processing other cases
                continue
                
            except Exception as e:
                error_msg = f"Unexpected error processing {case.scan_type} scan: {str(e)}"
                print(f"✗ {error_msg}")
                logging.error(error_msg, exc_info=True)  # Include stack trace for debugging
                failed_cases += 1
                # Continue processing other cases
                continue
        
        # Summary of processing results
        print(f"\n=== InferenceAPI processing complete ===")
        print(f"✓ Successfully processed: {successful_cases}/{len(cases)} cases")
        if failed_cases > 0:
            print(f"✗ Failed to process: {failed_cases}/{len(cases)} cases")
            logging.warning(f"Processing completed with {failed_cases} failures out of {len(cases)} total cases")
        else:
            logging.info(f"All {len(cases)} cases processed successfully")
        
        # Log final status
        if successful_cases == 0 and len(cases) > 0:
            error_msg = "All cases failed to process - check logs for detailed error information"
            print(f"✗ {error_msg}")
            logging.error(error_msg)
        elif successful_cases > 0:
            logging.info(f"Processing completed successfully for {successful_cases} cases")
    
    def _process_single_case(self, case: CaseData) -> None:
        """
        Process one case and save output to correct GC location.
        Handles primary and secondary scans separately with direct file paths.
        Implements comprehensive error handling for wrapper API calls.
        
        Args:
            case: CaseData object containing file paths and clickpoints
            
        Raises:
            FileNotFoundError: If required input files are missing
            RuntimeError: If wrapper API call fails or output handling fails
            PermissionError: If file access permissions are insufficient
        """
        print(f"  Processing {case.scan_type} scan with direct file paths...")
        logging.info(f"Starting processing of {case.scan_type} scan")
        
        # Validate required files exist with detailed error messages
        try:
            if not case.fu_image_path.exists():
                raise FileNotFoundError(f"Follow-up image not found: {case.fu_image_path}")
            if not case.bl_image_path.exists():
                raise FileNotFoundError(f"Baseline image not found: {case.bl_image_path}")
            if not case.bl_mask_path.exists():
                raise FileNotFoundError(f"Baseline mask not found: {case.bl_mask_path}")
                
            # Validate file readability
            if not os.access(case.fu_image_path, os.R_OK):
                raise PermissionError(f"Cannot read follow-up image: {case.fu_image_path}")
            if not os.access(case.bl_image_path, os.R_OK):
                raise PermissionError(f"Cannot read baseline image: {case.bl_image_path}")
            if not os.access(case.bl_mask_path, os.R_OK):
                raise PermissionError(f"Cannot read baseline mask: {case.bl_mask_path}")
                
        except (FileNotFoundError, PermissionError) as e:
            logging.error(f"File validation failed for {case.scan_type} scan: {str(e)}")
            raise
        
        # Create temporary files for clickpoints
        temp_files = None
        try:
            temp_files = self._prepare_temporary_files(case)
            logging.info(f"Created temporary files for {case.scan_type} scan")
            
        except Exception as e:
            error_msg = f"Failed to create temporary files for {case.scan_type} scan: {str(e)}"
            logging.error(error_msg)
            raise RuntimeError(error_msg) from e
        
        try:
            # Create final output file path directly (no temporary file)
            output_subfolder = 'primary-followup-ct-tumor-lesion-seg' if case.scan_type == 'primary' else 'secondary-followup-ct-tumor-lesion-seg'
            output_dir = self.output_root / output_subfolder
            output_dir.mkdir(parents=True, exist_ok=True)
            
            # Generate UUID filename with .mha extension for Grand Challenge
            output_filename = f"{uuid.uuid4()}.mha"
            final_output_file = output_dir / output_filename
            
            # Log fallback file usage
            if case.created_fallback_mask:
                logging.info(f"Using fallback zero mask for {case.scan_type} baseline")
            if case.created_fallback_clickpoints:
                logging.info(f"Using follow-up clickpoints as baseline fallback for {case.scan_type}")
            
            # Call the wrapper API with comprehensive error handling and debug VOI saving
            try:
                logging.info(f"Calling LongitudinalInferenceWrapper.predict_case() for {case.scan_type}")
                result = self.wrapper.predict_case(
                    bl_image_path=str(case.bl_image_path),
                    bl_mask_path=str(case.bl_mask_path),
                    bl_points_path=temp_files.bl_clickpoints_path,
                    fu_image_path=str(case.fu_image_path),
                    fu_points_path=temp_files.fu_clickpoints_path,
                    output_path=str(final_output_file),
                    debug_save_vois=True,  # Enable debug VOI saving
                    debug_output_dir="/tmp/debug"  # Save to debug directory
                )
                logging.info(f"LongitudinalInferenceWrapper.predict_case() completed successfully for {case.scan_type}")
                
            except AttributeError as e:
                error_msg = f"Wrapper API method not found or incorrectly called for {case.scan_type}: {str(e)}"
                logging.error(error_msg)
                raise RuntimeError(error_msg) from e
                
            except ValueError as e:
                error_msg = f"Invalid input parameters for wrapper API call on {case.scan_type}: {str(e)}"
                logging.error(error_msg)
                raise RuntimeError(error_msg) from e
                
            except MemoryError as e:
                error_msg = f"Insufficient memory for processing {case.scan_type} scan: {str(e)}"
                logging.error(error_msg)
                raise RuntimeError(error_msg) from e
                
            except Exception as e:
                error_msg = f"LongitudinalInferenceWrapper.predict_case() failed for {case.scan_type}: {str(e)}"
                logging.error(error_msg, exc_info=True)
                raise RuntimeError(error_msg) from e
            
            # Validate that the wrapper produced output
            if not final_output_file.exists():
                error_msg = f"Wrapper API did not produce output file for {case.scan_type}: {final_output_file}"
                logging.error(error_msg)
                raise RuntimeError(error_msg)
            
            # Validate file size
            file_size = final_output_file.stat().st_size
            if file_size == 0:
                error_msg = f"Output file is empty for {case.scan_type}: {final_output_file}"
                logging.error(error_msg)
                raise RuntimeError(error_msg)
            
            logging.info(f"Successfully saved output for {case.scan_type} to Grand Challenge location: {final_output_file}")
            print(f"  ✓ Prediction saved to Grand Challenge output: {final_output_file}")
            print(f"    Output subfolder: {output_subfolder}")
            print(f"    UUID filename: {output_filename}")
            
            # Log successful processing with metrics
            print(f"  ✓ {case.scan_type} scan processed successfully")
            logging.info(f"Successfully processed {case.scan_type} scan")
            
            # Log processing metrics if available
            if isinstance(result, dict):
                processing_time = result.get('processing_time', 0)
                num_lesions = result.get('num_lesions', 0)
                print(f"  ✓ Processing time: {processing_time:.2f}s")
                print(f"  ✓ Lesions processed: {num_lesions}")
                logging.info(f"Processing metrics for {case.scan_type}: time={processing_time:.2f}s, lesions={num_lesions}")
                
                if 'mean_dice' in result:
                    mean_dice = result['mean_dice']
                    print(f"  ✓ Mean Dice score: {mean_dice:.3f}")
                    logging.info(f"Mean Dice score for {case.scan_type}: {mean_dice:.3f}")
            else:
                logging.warning(f"Wrapper API returned non-dict result for {case.scan_type}: {type(result)}")
        
        except Exception as e:
            # Re-raise the exception to be handled by the calling method
            logging.error(f"Error in _process_single_case for {case.scan_type}: {str(e)}")
            raise
        
        finally:
            # Always clean up temporary files, even if processing failed
            if temp_files is not None:
                try:
                    self._cleanup_temporary_files(temp_files)
                    logging.info(f"Cleaned up temporary files for {case.scan_type}")
                except Exception as cleanup_error:
                    logging.warning(f"Failed to clean up temporary files for {case.scan_type}: {str(cleanup_error)}")
    
    def _prepare_temporary_files(self, case: CaseData) -> 'TempFiles':
        """
        Create temporary files for wrapper API input.
        Implements error handling for temporary file creation and JSON serialization.
        
        Args:
            case: CaseData object containing clickpoints
            
        Returns:
            TempFiles object with paths to temporary clickpoint files
            
        Raises:
            RuntimeError: If temporary directory creation fails
            PermissionError: If cannot write to temporary directory
            ValueError: If clickpoint data is invalid
        """
        import tempfile
        import json
        
        # Create temporary directory with error handling
        try:
            temp_dir = Path(tempfile.mkdtemp(prefix="inference_api_"))
            logging.info(f"Created temporary directory: {temp_dir}")
        except (OSError, PermissionError) as e:
            error_msg = f"Failed to create temporary directory: {str(e)}"
            logging.error(error_msg)
            raise RuntimeError(error_msg) from e
        
        # Validate clickpoint data
        if not case.bl_clickpoints:
            error_msg = f"Baseline clickpoints are None or empty for {case.scan_type}"
            logging.error(error_msg)
            raise ValueError(error_msg)
        
        if not case.fu_clickpoints:
            error_msg = f"Follow-up clickpoints are None or empty for {case.scan_type}"
            logging.error(error_msg)
            raise ValueError(error_msg)
        
        # Convert clickpoints to wrapper API format and save to temporary files
        bl_temp_path = temp_dir / "bl_clickpoints.json"
        fu_temp_path = temp_dir / "fu_clickpoints.json"
        
        try:
            # Baseline clickpoints
            bl_clickpoints_data = {
                "points": [
                    {"name": str(lesion_id), "point": coords}
                    for lesion_id, coords in case.bl_clickpoints.items()
                ]
            }
            
            # Validate clickpoint format
            for lesion_id, coords in case.bl_clickpoints.items():
                if not isinstance(coords, list) or len(coords) != 3:
                    error_msg = f"Invalid baseline clickpoint format for lesion {lesion_id}: {coords}"
                    logging.error(error_msg)
                    raise ValueError(error_msg)
            
            with open(bl_temp_path, 'w') as f:
                json.dump(bl_clickpoints_data, f, indent=2)
            logging.info(f"Created baseline clickpoints file: {bl_temp_path}")
            
        except (OSError, PermissionError) as e:
            error_msg = f"Failed to write baseline clickpoints file: {str(e)}"
            logging.error(error_msg)
            raise RuntimeError(error_msg) from e
        except (TypeError, ValueError) as e:
            error_msg = f"Invalid baseline clickpoint data: {str(e)}"
            logging.error(error_msg)
            raise ValueError(error_msg) from e
        
        try:
            # Follow-up clickpoints
            fu_clickpoints_data = {
                "points": [
                    {"name": str(lesion_id), "point": coords}
                    for lesion_id, coords in case.fu_clickpoints.items()
                ]
            }
            
            # Validate clickpoint format
            for lesion_id, coords in case.fu_clickpoints.items():
                if not isinstance(coords, list) or len(coords) != 3:
                    error_msg = f"Invalid follow-up clickpoint format for lesion {lesion_id}: {coords}"
                    logging.error(error_msg)
                    raise ValueError(error_msg)
            
            with open(fu_temp_path, 'w') as f:
                json.dump(fu_clickpoints_data, f, indent=2)
            logging.info(f"Created follow-up clickpoints file: {fu_temp_path}")
            
        except (OSError, PermissionError) as e:
            error_msg = f"Failed to write follow-up clickpoints file: {str(e)}"
            logging.error(error_msg)
            raise RuntimeError(error_msg) from e
        except (TypeError, ValueError) as e:
            error_msg = f"Invalid follow-up clickpoint data: {str(e)}"
            logging.error(error_msg)
            raise ValueError(error_msg) from e
        
        return TempFiles(
            temp_dir=temp_dir,
            bl_clickpoints_path=str(bl_temp_path),
            fu_clickpoints_path=str(fu_temp_path)
        )
    

    
    def _cleanup_temporary_files(self, temp_files: 'TempFiles') -> None:
        """
        Clean up temporary files with comprehensive error handling.
        
        Args:
            temp_files: TempFiles object containing paths to clean up
        """
        import shutil
        
        if temp_files is None:
            logging.warning("Cannot cleanup temporary files: temp_files is None")
            return
        
        try:
            temp_dir_path = Path(temp_files.temp_dir)
            if temp_dir_path.exists():
                shutil.rmtree(temp_dir_path)
                logging.info(f"Successfully cleaned up temporary directory: {temp_dir_path}")
            else:
                logging.info(f"Temporary directory already removed: {temp_dir_path}")
                
        except PermissionError as e:
            error_msg = f"Permission denied while cleaning up temporary files: {str(e)}"
            print(f"Warning: {error_msg}")
            logging.warning(error_msg)
            
        except OSError as e:
            error_msg = f"OS error while cleaning up temporary files: {str(e)}"
            print(f"Warning: {error_msg}")
            logging.warning(error_msg)
            
        except Exception as e:
            error_msg = f"Unexpected error while cleaning up temporary files: {str(e)}"
            print(f"Warning: {error_msg}")
            logging.warning(error_msg)
    
    def _validate_gc_output_structure(self) -> None:
        """
        Validate that the output root is set up correctly for Grand Challenge.
        Creates the expected output directory structure.
        """
        # Grand Challenge expects outputs in /output/images/{subfolder}/
        # Ensure the base structure exists
        if not self.output_root.exists():
            self.output_root.mkdir(parents=True, exist_ok=True)
        
        # Validate that we can write to the output directory
        test_file = self.output_root / ".write_test"
        try:
            test_file.touch()
            test_file.unlink()
        except Exception as e:
            raise RuntimeError(f"Cannot write to output directory {self.output_root}: {e}")
        
        print(f"✓ Grand Challenge output structure validated: {self.output_root}")


@dataclass
class TempFiles:
    """Data structure to hold temporary file paths."""
    temp_dir: Path
    bl_clickpoints_path: str
    fu_clickpoints_path: str