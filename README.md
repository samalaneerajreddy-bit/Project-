# Project-
# ============================================
# BUILT-UP AREA DETECTION (Google Colab)
# ============================================

# Install libraries
!pip -q install opencv-python matplotlib

import cv2
import numpy as np
import matplotlib.pyplot as plt
from google.colab import files

# Upload image
uploaded = files.upload()

# Get uploaded file name
image_path = list(uploaded.keys())[0]

# Read image
image = cv2.imread(image_path)

# Convert BGR to RGB
rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Convert to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Gaussian Blur
blur = cv2.GaussianBlur(gray, (5,5), 0)

# Edge Detection
edges = cv2.Canny(blur, 50, 150)

# Morphological Closing
kernel = np.ones((5,5), np.uint8)
closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

# Find contours
contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

mask = np.zeros(gray.shape, dtype=np.uint8)

for cnt in contours:
    if cv2.contourArea(cnt) > 100:
        cv2.drawContours(mask, [cnt], -1, 255, -1)

# Overlay
overlay = rgb.copy()
overlay[mask == 255] = [255, 0, 0]

# Display
plt.figure(figsize=(15,5))

plt.subplot(1,3,1)
plt.imshow(rgb)
plt.title("Original Image")
plt.axis("off")

plt.subplot(1,3,2)
plt.imshow(mask, cmap="gray")
plt.title("Built-up Mask")
plt.axis("off")

plt.subplot(1,3,3)
plt.imshow(overlay)
plt.title("Detected Built-up Areas")
plt.axis("off")

plt.show()
