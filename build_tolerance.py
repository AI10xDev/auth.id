
import os
import glob
import numpy as np
import tqdm
from utils import embed
from compare import euclidean_distance, t_statistic_tolerance

def get_all_images(directory):
    """
    Recursively find all images in a directory.
    """
    extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
    images = []
    for ext in extensions:
        images.extend(glob.glob(os.path.join(directory, '**', ext), recursive=True))
    return images

def calculate_image_tolerance(reference_db_path: str, external_db_path: str, max_external_images=10) -> dict:
    """
    Measures the tolerance stats between a reference database and an external database.
    
    Args:
        reference_db_path: Path to folder containing known faces (e.g. user).
        external_db_path: Path to folder containing unknown faces (e.g. LFW).
        max_external_images: Limit processing to avoid taking too long.
        
    Returns:
        Dictionary containing statistics (mean, std, min, max) for distance and tolerance.
    """
    print(f"Scanning reference images in {reference_db_path}...")
    ref_images = get_all_images(reference_db_path)
    print(f"Found {len(ref_images)} reference images.")
    
    print(f"Scanning external images in {external_db_path}...")
    ext_images = get_all_images(external_db_path)
    print(f"Found {len(ext_images)} external images.")
    
    if len(ref_images) == 0:
        print("Error: No reference images found.")
        return {}
        
    if len(ext_images) == 0:
        print("Error: No external images found.")
        return {}

    # Pre-calculate reference embed
    print("Computing reference embed...")
    ref_embed = []
    for img_path in ref_images:
        emb = embed(img_path)
        if emb is not None:
            ref_embed.append(emb)
        else:
            print(f"Skipping {img_path} (no face detected)")
            
    if not ref_embed:
        print("Error: Could not extract embed from any reference images.")
        return {}

    # Sample external images if too many
    if len(ext_images) > max_external_images:
        import random
        # fix seed for reproducibility
        random.seed(42)
        ext_images = random.sample(ext_images, max_external_images)
        print(f"Sampled {len(ext_images)} external images for processing.")

    distances = []
    tolerances = []
    
    print("Computing distances against external database...")
    for ext_img_path in tqdm.tqdm(ext_images):
        ext_emb = embed(ext_img_path)
        if ext_emb is None:
            continue
            
        # Compare with each reference embedding
        # We can take the min distance (closest match) or average.
        # Usually for "is this person in valid set", we check if min distance < threshold.
        # So we want to see the distribution of "closest match" distances for impostors.
        
        img_distances = []
        img_tolerances = []
        
        for ref_emb in ref_embed:
            dist = euclidean_distance(ref_emb, ext_emb)
            tol = t_statistic_tolerance(ref_emb, ext_emb)
            img_distances.append(float(dist))
            img_tolerances.append(float(tol))
            
        if img_distances:
            # For verification, we care about the BEST match (minimum distance)
            # If the best match is still far, then it's permitted.
            # But "tolerance" as defined in compare.py seems to be a custom metric.
            distances.append(min(img_distances))
            tolerances.append(max(img_tolerances) if img_tolerances else 0) # Higher t-stat might mean more different? Need to check semantics.
            print("Distance:", min(img_distances))
            print("Tolerance:", max(img_tolerances))

    if not distances:
        print("No valid comparisons made.")
        return {}
        
    stats = {
        'distance_mean': np.mean(distances),
        'distance_std': np.std(distances),
        'distance_min': np.min(distances),
        'distance_max': np.max(distances),
        'tolerance_mean': np.mean(tolerances),
        'tolerance_std': np.std(tolerances),
        'tolerance_min': np.min(tolerances),
        'tolerance_max': np.max(tolerances),
        'count': len(distances)
    }
    
    return stats

def tolerance_measure():
    # Example usage
    # Assuming user has some images in Pictures/Webcam and we have lfw_database
    ref_dir = "/home/emmanuel-nsanga/Pictures/Webcam"
    ext_dir = "/home/emmanuel-nsanga/Pictures/Webcam"
    
    # Check if ref dir exists, otherwise use a dummy
    if not os.path.exists(ref_dir):
        print(f"Reference directory {ref_dir} does not exist. Please update path in __main__.")
    else:
        results = calculate_image_tolerance(ref_dir, ext_dir, max_external_images=10)
        print(results)
        return(results['tolerance_mean'])
        


if __name__ == "__main__":
    print("tolerance mean: %s" % tolerance_measure())
