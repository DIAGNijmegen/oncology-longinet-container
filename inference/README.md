# Longitudinal Lesion Segmentation API

A simple, production-ready API for longitudinal lesion segmentation using the LongiNet model. Process baseline and follow-up medical images to predict lesion evolution with a single function call.

## Quick Start (1 minute setup)

```python
from inference.longitudinal_inference_wrapper import LongitudinalInferenceWrapper

# Initialize the wrapper with your model
wrapper = LongitudinalInferenceWrapper(
    model_path="/path/to/your/model.pt"
)

# Process a longitudinal case
result = wrapper.predict_case(
    bl_image_path="baseline_image.nii.gz",
    bl_mask_path="baseline_mask.nii.gz", 
    bl_points_path="baseline_points.json",
    fu_image_path="followup_image.nii.gz",
    fu_points_path="followup_points.json",
    output_path="prediction.nii.gz",
    fu_mask_path="followup_mask.nii.gz"  # Optional: for evaluation
)

print(f"Processed {result['num_lesions']} lesions")
print(f"Mean Dice score: {result['mean_dice']:.3f}")
```

## API Reference

### LongitudinalInferenceWrapper

The main class for longitudinal lesion segmentation.

#### `__init__(model_path, voi_size=(64, 128, 128))`

Initialize the wrapper with a trained model.

**Parameters:**
- `model_path` (str): Path to the trained LongiNet model (.pt file)
- `voi_size` (tuple): VOI dimensions as (depth, height, width). Default: (64, 128, 128)

#### `predict_case(...)`

Process a complete longitudinal case from file paths.

**Parameters:**
- `bl_image_path` (str): Baseline image file (.nii.gz)
- `bl_mask_path` (str): Baseline lesion mask file (.nii.gz)
- `bl_points_path` (str): Baseline clickpoints file (.json)
- `fu_image_path` (str): Follow-up image file (.nii.gz)
- `fu_points_path` (str): Follow-up clickpoints file (.json)
- `output_path` (str): Where to save the prediction (.nii.gz)
- `fu_mask_path` (str, optional): Follow-up ground truth for evaluation

**Returns:**
- `dict`: Results containing `num_lesions`, `dice_scores`, `mean_dice`, `processing_time`

**Note:** The output prediction will have proper lesion IDs assigned to connected components based on the nearest follow-up clickpoints. Each connected component in the prediction gets the ID of its nearest clickpoint in physical space.

#### `predict_case_with_coordinates(...)`

Process a case using direct coordinate lists instead of JSON files.

**Parameters:**
- Same as `predict_case()` but replace `*_points_path` with:
- `bl_coordinates` (list): List of [x, y, z] baseline coordinates
- `fu_coordinates` (list): List of [x, y, z] follow-up coordinates

## Input File Formats

### Medical Images
- **Supported formats:** NIfTI (.nii, .nii.gz), MHA (.mha)
- **Requirements:** Baseline and follow-up images should be spatially aligned

> **⚠️ Important Coordinate Order Note:**
> - **NumPy arrays:** Use (z, y, x) indexing order (depth, rows, columns)
> - **SimpleITK:** Uses (x, y, z) coordinate order (columns, rows, depth)
> - **Clickpoints:** Should be provided in world coordinates (x, y, z) format
> - The API handles coordinate transformations internally

### Clickpoints JSON Format
```json
{
  "1": {"world": [x1, y1, z1]},
  "2": {"world": [x2, y2, z2]},
  "3": {"world": [x3, y3, z3]}
}
```

### Lesion Masks
- **Format:** Binary NIfTI files (.nii.gz)
- **Values:** 0 = background, lesion_id = lesion pixels
- **Requirement:** Lesion IDs should match clickpoint keys

## Complete Example

```python
import os
from inference.longitudinal_inference_wrapper import LongitudinalInferenceWrapper

# Initialize wrapper
model_path = "/data/models/longinet_model.pt"
wrapper = LongitudinalInferenceWrapper(model_path)

# Process multiple cases
cases = ["case_001", "case_002", "case_003"]
results = []

for case_id in cases:
    try:
        result = wrapper.predict_case(
            bl_image_path=f"/data/{case_id}_BL_img.nii.gz",
            bl_mask_path=f"/data/{case_id}_BL_mask.nii.gz",
            bl_points_path=f"/data/{case_id}_BL.json",
            fu_image_path=f"/data/{case_id}_FU_img.nii.gz", 
            fu_points_path=f"/data/{case_id}_FU.json",
            output_path=f"/results/{case_id}_prediction.nii.gz",
            fu_mask_path=f"/data/{case_id}_FU_mask.nii.gz"
        )
        
        results.append({
            'case_id': case_id,
            'num_lesions': result['num_lesions'],
            'mean_dice': result['mean_dice'],
            'processing_time': result['processing_time']
        })
        
        print(f"✓ {case_id}: {result['num_lesions']} lesions, "
              f"Dice = {result['mean_dice']:.3f}")
              
    except Exception as e:
        print(f"✗ {case_id}: Failed - {e}")

# Summary statistics
total_lesions = sum(r['num_lesions'] for r in results)
mean_dice = sum(r['mean_dice'] for r in results) / len(results)
print(f"\nProcessed {len(results)} cases, {total_lesions} lesions")
print(f"Average Dice score: {mean_dice:.3f}")
```

## Error Handling

The API provides clear error messages for common issues:

```python
try:
    result = wrapper.predict_case(...)
except FileNotFoundError as e:
    print(f"Missing file: {e}")
except ValueError as e:
    print(f"Invalid input: {e}")
except RuntimeError as e:
    print(f"Processing failed: {e}")
```

## Lesion ID Assignment

The API automatically assigns correct lesion IDs to prediction components:

- **Connected Components:** Each connected region in the prediction gets analyzed
- **Nearest Clickpoint:** Each component is assigned the ID of its nearest follow-up clickpoint
- **Physical Distance:** Assignment uses physical coordinates (mm), not voxel indices
- **Automatic Handling:** No additional configuration needed - works with standard clickpoint files

**Example Output:**
```python
# Input: Binary prediction with multiple connected components
# Follow-up clickpoints: {"1": [x1,y1,z1], "2": [x2,y2,z2], "3": [x3,y3,z3]}
# Output: Labeled prediction where each component has the correct lesion ID (1, 2, or 3)
```

## Performance Tips

- **Reuse wrapper instance:** Initialize once, process multiple cases
- **Memory management:** Call `wrapper.clear_cache()` if memory usage is high
- **Batch processing:** Process cases in batches for large datasets

---

## Technical Details

### VOI Processor Architecture

The Volume of Interest (VOI) processor handles the extraction and reconstruction of lesion regions:

#### **Extraction Process:**
1. **Lesion Matching:** Matches baseline and follow-up lesions using clickpoint coordinates
2. **VOI Extraction:** Extracts 3D regions around each lesion pair with configurable size
3. **Coordinate Transformation:** Converts between world coordinates and voxel indices
4. **Intensity Normalization:** Applies consistent preprocessing to extracted regions

#### **Key Components:**
- `VolumeProcessor`: Main class handling VOI operations
- `VOISample`: Data structure containing paired baseline/follow-up regions
- **Spatial Alignment:** Ensures consistent coordinate systems between timepoints
- **Memory Optimization:** Processes VOIs individually to handle large volumes

#### **Reconstruction Process:**
1. **Volume Initialization:** Creates output volume matching follow-up image dimensions
2. **Prediction Merging:** Places individual VOI predictions back into full volume
3. **Overlap Handling:** Manages overlapping predictions using maximum value strategy
4. **Spatial Consistency:** Maintains original image spacing and orientation

### Isolated Inference Engine

The `isolated_inference_simple.py` module provides direct VOI-level inference:

#### **Core Functionality:**
- **Model Loading:** Loads pre-trained LongiNet models with proper device handling
- **Batch Processing:** Processes multiple VOI samples efficiently
- **Tensor Management:** Handles GPU/CPU tensor operations and memory cleanup
- **Prediction Generation:** Produces binary segmentation masks for lesion evolution

#### **Processing Pipeline:**
1. **Input Validation:** Checks VOI sample format and dimensions
2. **Tensor Conversion:** Converts VOI data to model-compatible tensors
3. **Model Inference:** Runs forward pass through LongiNet architecture
4. **Post-processing:** Applies thresholding and converts back to numpy arrays
5. **Evaluation:** Calculates Dice scores when ground truth is available

#### **Integration Points:**
- Used by `LongitudinalInferenceWrapper` for actual prediction generation
- Accepts `VOISample` objects from the VOI processor
- Returns prediction arrays that feed into the reconstruction pipeline
- Handles both single VOI and batch processing modes

#### **Memory Management:**
- Automatic GPU memory cleanup after inference
- Configurable batch sizes for memory-constrained environments
- Efficient tensor operations to minimize memory footprint

The combination of VOI processing and isolated inference provides a complete pipeline from full medical volumes to lesion-specific predictions, with the wrapper API abstracting all complexity for end users.