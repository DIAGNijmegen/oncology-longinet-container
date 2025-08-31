from pathlib import Path
import warnings
import os
import yaml
from box import Box

from processors.data_processor import DataProcessor
from processors.inference_api import InferenceAPI

# Suppress warnings
warnings.filterwarnings('ignore')
os.environ['PYTHONWARNINGS'] = 'ignore'


class MASTBaseline:
    """  
    MASTBaseline is the top level class that manages VOI (Volume of Interest) 
    extraction and inference processing.
    """
    

    def __init__(self, config_path: str = "config/config.yaml"):
        """
        Initialize the MAST baseline processor using configuration from YAML file.

        Args:
            config_path (str): Path to the configuration file
        """
        # Load configuration
        self.config = self.load_config(config_path)
        
        self.data_processor = DataProcessor(
            input_root=Path(self.config.grand_challenge.input_path)
        )
        
        # Initialize inference API as None - it'll be created on demand
        self.inference_api = None
    
    def _init_inference_api(self):
        """Initialize the inference API if it hasn't been already."""
        if self.inference_api is None:
            print("Initializing inference API...")
            try:
                # Use default VOI size from LongitudinalInferenceWrapper (64, 128, 128)
                self.inference_api = InferenceAPI(
                    model_path=Path(self.config.paths.model_folder),
                    output_root=Path(self.config.grand_challenge.output_path)
                )
                print("✓ Inference API initialized successfully")
            except (FileNotFoundError, ImportError, RuntimeError) as e:
                print(f"✗ Failed to initialize inference API: {str(e)}")
                print("Please check your model path and dependencies.")
                return None
            except Exception as e:
                print(f"✗ Unexpected error initializing inference API: {str(e)}")
                return None
        return self.inference_api
    
    @staticmethod
    def load_config(config_path: str) -> Box:
        """
        Load configuration from YAML file.

        Args:
            config_path (str): Path to the configuration file

        Returns:
            Box: Configuration object with dot notation access

        Raises:
            FileNotFoundError: If config file doesn't exist
            yaml.YAMLError: If config file is invalid
        """
        try:
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            return Box(config)
        except FileNotFoundError:
            raise FileNotFoundError(f"Configuration file not found at {config_path}")
        except yaml.YAMLError as e:
            raise yaml.YAMLError(f"Error parsing configuration file: {e}")
    
    def prepare_data(self) -> list:
        """
        Prepare a data object that holds all information required by the processors,
        such as file paths, clickpoints etc.

        Returns:
            list: List of CaseData objects containing file paths and clickpoints.
        """
        return self.data_processor.prepare_cases()
    
    def process_cases(self, cases: list) -> None:
        """
        Process the cases using the simplified inference API.

        Args:
            cases (list): List of CaseData objects containing file paths and clickpoints
        """
        # Initialize the inference API
        inference_api = self._init_inference_api()
        if inference_api is None:
            print("Inference API initialization failed. Check your configuration.")
            return
            
        print("\n=== Starting MAST Lesion Segmentation ===\n")
        
        # Process all cases using the wrapper API
        inference_api.process_cases(cases)
        
        print("\n=== Processing Complete ===\n")
    
    
    def run(self) -> None:
        """
        Execute the MAST baseline pipeline.
        """
        cases = self.prepare_data()
        self.process_cases(cases)



def main():
    try:
        processor = MASTBaseline()
        processor.run()
    except (FileNotFoundError, yaml.YAMLError) as e:
        print(f"Error: {e}")
        print("Please ensure config.yaml exists and is properly formatted.")
        exit(1)


if __name__ == "__main__":
    main()



