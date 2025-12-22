from insightface.app import FaceAnalysis
import cv2
import os
import random

import numpy as np
import sys


from compare import compare
from utils import embed



from build_tolerance import tolerance_measure
#add to /lib/security



# Initialize the app once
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


def face_verify(facex1, facex2):
    facex1 = embed(facex1)
    known_face_encoding = embed(facex2)
    #tolerance = tolerance_measure()
    matches = compare(facex1, known_face_encoding)
    if matches > 0.15: #measure of margin for error - inversely propotional to error rate
        print("TRUE")
    else:
        return False




if __name__ == "__main__":
    print(face_verify('/home/emmanuel-nsanga/Pictures/Webcam/capture1.jpg', '/home/emmanuel-nsanga/Pictures/Webcam/capture2.jpg'))
