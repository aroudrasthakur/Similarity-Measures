import numpy as np
import tensorflow as tf
import json
import os

dataset = tf.keras.datasets.mnist
(training_set, test_set) = dataset.load_data()
(training_images, training_labels) = training_set
(test_images, test_labels) = test_set


def shape_context_descriptor(points, nbins_r=5, nbins_theta=12, r_inner=0.05, r_outer=0.5):
    if len(points) == 0:
        return np.zeros((0, nbins_r * nbins_theta))

    descriptors = []
    dist_matrix = np.linalg.norm(points[:, None] - points, axis=2)

    if dist_matrix.size > 0:
        max_dist = np.max(dist_matrix) if np.max(dist_matrix) > 0 else 1.0
        dist_matrix = dist_matrix / max_dist

    r_bins = np.logspace(np.log10(r_inner), np.log10(r_outer), nbins_r)
    theta_bins = np.linspace(-np.pi, np.pi, nbins_theta + 1)

    for i, point in enumerate(points):
        relative_positions = points - point
        angles = np.arctan2(relative_positions[:, 1], relative_positions[:, 0])
        distances = dist_matrix[i]

        hist, _, _ = np.histogram2d(
            distances, angles,
            bins=[r_bins, theta_bins],
            range=[[0, r_outer], [-np.pi, np.pi]]
        )

        # Normalize histogram
        if hist.sum() > 0:
            hist = hist / hist.sum()

        descriptors.append(hist.flatten())

    return np.array(descriptors)


output_dir = "mnist_shape_context"
os.makedirs(output_dir, exist_ok=True)

num_images = 5000

for i in range(min(num_images, len(training_images))):
    if i % 10 == 0:
        print(f"Processing training image {i}/{num_images}")

    points = np.column_stack(np.where(training_images[i] > 0))

    descriptors = shape_context_descriptor(points)

    output_file = os.path.join(output_dir, f"train_{i}_label_{training_labels[i]}.json")

    with open(output_file, 'w') as f:
        json.dump({
            "label": int(training_labels[i]),
            "points": points.tolist(),
            "descriptors": descriptors.tolist()
        }, f)

for i in range(min(num_images, len(test_images))):
    if i % 10 == 0:
        print(f"Processing test image {i}/{num_images}")

    points = np.column_stack(np.where(test_images[i] > 128))

    max_points = 100
    if len(points) > max_points:
        indices = np.random.choice(len(points), max_points, replace=False)
        points = points[indices]

    descriptors = shape_context_descriptor(points)

    output_file = os.path.join(output_dir, f"test_{i}_label_{test_labels[i]}.json")

    with open(output_file, 'w') as f:
        json.dump({
            "label": int(test_labels[i]),
            "points": points.tolist(),
            "descriptors": descriptors.tolist()
        }, f)

print(f"Processing complete. Files saved to {output_dir}/")