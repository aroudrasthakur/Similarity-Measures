import numpy as np
import tensorflow as tf
from scipy.ndimage import distance_transform_edt
import csv


dataset = tf.keras.datasets.mnist
(training_set, test_set) = dataset.load_data()
(training_images, training_labels) = training_set
(test_images, test_labels) = test_set


def binarize_image(image):
    return (image > 0).astype(np.uint8)


def distance_transform(image):
    binary_image = binarize_image(image)
    print(binary_image)
    return distance_transform_edt(binary_image == 0)


def save_distance_transforms_to_csv(images, filename):
    with open(filename, mode="w", newline="") as file:
        writer = csv.writer(file)
        for i, image in enumerate(images):
            distances = distance_transform(image).flatten()
            distances = np.append(distances, -1)
            writer.writerow(distances)
            print(f"Processed image {i + 1}/{len(images)}")


# save_distance_transforms_to_csv(training_images, "training_distances.csv")
# save_distance_transforms_to_csv(test_images, "test_distances.csv")
print(distance_transform(training_images[0]))

print("Distance transforms have been saved to CSV files.")
