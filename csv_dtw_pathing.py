import numpy as np
import tensorflow as tf
from scipy.spatial import KDTree
from rdp import rdp
import matplotlib.pyplot as plt


dataset = tf.keras.datasets.mnist
(training_set, test_set) = dataset.load_data()
(training_images, training_labels) = training_set
(test_images, test_labels) = test_set

def travelling_salesman(points, distance_threshold):
    n_points = len(points)
    visited = np.zeros(n_points, dtype=bool)
    segments = []
    ordered_points = []

    distances = np.linalg.norm(points[:, np.newaxis] - points, axis=2)

    total_distances = np.sum(distances, axis=1)
    start_index = np.argmin(total_distances)

    visited[start_index] = True
    ordered_points.append(points[start_index])
    current_index = start_index

    for _ in range(1, n_points):
        remaining_points = points[~visited]
        remaining_distances = np.linalg.norm(remaining_points - points[current_index], axis=1)

        within_threshold_indices = np.where(remaining_distances <= distance_threshold)[0]

        if within_threshold_indices.size > 0:
            nearest_index_in_remaining = within_threshold_indices[
                np.argmin(remaining_distances[within_threshold_indices])]
            nearest_index = np.where(~visited)[0][nearest_index_in_remaining]

            current_index = nearest_index
            visited[current_index] = True
            ordered_points.append(points[current_index])
        else:
            segments.append(np.array(ordered_points))
            ordered_points = []

            remaining_unvisited_indices = np.where(~visited)[0]
            if remaining_unvisited_indices.size > 0:
                current_index = remaining_unvisited_indices[0]
                visited[current_index] = True
                ordered_points.append(points[current_index])

    if ordered_points:
        segments.append(np.array(ordered_points))

    return segments


def tree_traversal(series1, distance_threshold):
    tree1 = KDTree(series1)
    n_points = len(series1)
    visited = np.zeros(n_points, dtype=bool)
    ordered_points = []
    segments = []

    current_index = 0
    visited[current_index] = True
    ordered_points.append(series1[current_index])

    for i in range(1, n_points):
        distances, neighbors = tree1.query(series1[current_index], k=n_points)

        for dist, neighbor_index in zip(distances, neighbors):
            if not visited[neighbor_index]:
                if dist <= distance_threshold:
                    ordered_points.append(series1[neighbor_index])
                else:
                    segments.append(np.array(ordered_points))
                    ordered_points = [series1[neighbor_index]]

                visited[neighbor_index] = True
                current_index = neighbor_index
                break
    segments.append(np.array(ordered_points))
    return segments


def average_nearby_points(series_avg, tree_avg, radius_avg):
    avg_points = []
    for point in series_avg:
        indices = tree_avg.query_ball_point(point, radius_avg)
        if indices:
            nearby_points = series_avg[indices]
            avg_point = np.mean(nearby_points, axis=0)
            avg_points.append(avg_point)
    return np.array(avg_points)


def average_nearby_points(series_avg, tree_avg, radius_avg):
    avg_points = []
    for point in series_avg:
        indices = tree_avg.query_ball_point(point, radius_avg)
        if indices:
            nearby_points = series_avg[indices]
            avg_point = np.mean(nearby_points, axis=0)
            avg_points.append(avg_point)
    return np.array(avg_points)


def create_array(points):
    array = np.zeros((28, 28), dtype=int)

    for point in points:
        x, y = np.round(point).astype(int)

        if 0 <= x < 28 and 0 <= y < 28:
            array[x, y] = 255

    return array


def show_image(image_show):
    plt.imshow(image_show, cmap='gray')
    plt.show()


filename = "second_points_training.csv"

with open(filename, "w") as f:

    for x in range(0, 5000):
        print(x+1)
        series = np.column_stack(np.where(training_images[x] > 0))

        tree = KDTree(series)
        dist_threshold = 4
        radius = 2
        averaged_points = average_nearby_points(series, tree, radius)
        averaged_points = np.unique(averaged_points, axis=0)
        tree_averaged = KDTree(averaged_points)
        second_averaged_points = average_nearby_points(averaged_points, tree_averaged, radius)
        second_averaged_points = np.unique(second_averaged_points, axis=0)

        # tree_original = tree_traversal(series, dist_threshold)
        # tree_original.sort(key=lambda x: x[0, 0])
        combined = np.vstack(second_averaged_points[:])
        combined_rounded = np.round(combined).astype(int)

        flattened_array = combined_rounded.flatten()

        stringified_array = ",".join(map(str, flattened_array))

        f.write(stringified_array + "\n")
