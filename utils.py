
from insightface.app import FaceAnalysis
import cv2
import os
import random

import numpy as np
import sys

app = FaceAnalysis(name="buffalo_l", providers=['CPUExecutionProvider'])
app.prepare(ctx_id=0, det_size=(640, 640))



def embed(image_path):
    # Check if image_path is a path or already an image array
    if isinstance(image_path, str):
        img = cv2.imread(image_path)
    else:
        img = image_path
        
    if img is None:
        print(f"Warning: Could not read image {image_path}")
        return None

    faces = app.get(img)

    if not faces:
        return None

    # Return the first face's embedding
    faceid_embeds = faces[0].normed_embedding
    return faceid_embeds
