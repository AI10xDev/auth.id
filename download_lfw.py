
import os
import tqdm
from datasets import load_dataset
from PIL import Image

def main():
    print("Loading LFW dataset from Hugging Face (bitmind/lfw)...")
    try:
        # Load the dataset
        dataset = load_dataset("bitmind/lfw", split="train")
    except Exception as e:
        print(f"Error loading dataset: {e}")
        print("Please ensure 'datasets' library is installed: pip install datasets")
        return


    output_dir = "lfw_database"
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Dataset contains {len(dataset)} items.")
    print(f"Dataset features: {dataset.features}")
    print(f"First item keys: {dataset[0].keys()}")

    print(f"Saving images to {output_dir}...")
    
    # Get the class names (person names)
    names = None
    label_key = 'label'
    
    if 'label' in dataset.features:
        if hasattr(dataset.features['label'], 'names'):
            names = dataset.features['label'].names
    elif 'person' in dataset.features:
        label_key = 'person'
        if hasattr(dataset.features['person'], 'names'):
            names = dataset.features['person'].names
    
    # Check if we can find a suitable label column if not 'label'
    if label_key not in dataset.column_names:
        # Try to guess
        potential_labels = [c for c in dataset.column_names if c != 'image']
        if potential_labels:
            label_key = potential_labels[0]
            print(f"Guessed label key: {label_key}")
            if hasattr(dataset.features[label_key], 'names'):
                names = dataset.features[label_key].names


    for i, item in enumerate(dataset):
        image = item['image']
        
        # Try to get meaningful name from filename if available
        if 'filename' in item:
            original_filename = item['filename']
            # LFW format is typically Person_Name_0001.jpg
            # We want to extract "Person_Name"
            # Split by '_' and take all but last part (which is the number)
            parts = original_filename.rsplit('_', 1)
            if len(parts) > 1:
                person_name = parts[0]
                person_dir = os.path.join(output_dir, person_name)
                os.makedirs(person_dir, exist_ok=True)
                save_path = os.path.join(person_dir, original_filename)
            else:
                 # Unexpected format, just save in root
                save_path = os.path.join(output_dir, original_filename)
        else:
            # Fallback
            filename = f"face_{i}.jpg"
            save_path = os.path.join(output_dir, filename)
        
        image.save(save_path)
        
        if i % 100 == 0:
            print(f"Processed {i} images...", end='\r')
            
    print(f"\nDownload and extraction complete. Images saved in '{output_dir}'.")

if __name__ == "__main__":
    main()


