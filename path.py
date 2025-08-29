import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from scipy.spatial import KDTree
from rdp import rdp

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


def plot_segments(segments, title):
    plt.figure(figsize=(10, 10))
    cmap = plt.get_cmap('hsv')
    for i, segment in enumerate(segments):
        color = cmap(i / len(segments))
        if segment.ndim == 2 and segment.shape[1] == 2:
            plt.plot(segment[:, 1], segment[:, 0], color=color, label=f"Segment {i + 1}", linewidth=2)
            plt.scatter(segment[0, 1], segment[0, 0], marker='s',  s=60, color=color)
            plt.scatter(segment[-1, 1], segment[-1, 0], marker='x', s=150, linewidths=3, color=color)
            plt.scatter(segment[:, 1], segment[:, 0], s=10, color=color)

    plt.xlim(0, 25)
    plt.ylim(25, 0)
    plt.legend()
    plt.title(title)
    plt.xlabel("X-axis")
    plt.ylabel("Y-axis")
    plt.show()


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


def show_image(image_show):
    plt.imshow(image_show, cmap='gray')
    plt.show()


def simplify_path(points, epsilon=1.0):
    simplified = rdp(points, epsilon=epsilon)
    return np.array(simplified)


index = 10
filter_number = 3
image = training_images[index]
show_image(image)

series = np.column_stack(np.where(image > 0))

tree = KDTree(series)
radius = 2
averaged_points = average_nearby_points(series, tree, radius)
averaged_points = np.unique(averaged_points, axis=0)
tree_averaged = KDTree(averaged_points)
second_averaged_points = average_nearby_points(averaged_points, tree_averaged, radius)
second_averaged_points = np.unique(second_averaged_points, axis=0)
filtered_second = second_averaged_points[::filter_number]

dist_threshold = 4
series_tree = tree_traversal(series, dist_threshold)
avg_tree = tree_traversal(averaged_points, dist_threshold)
salesman_avg = travelling_salesman(averaged_points, dist_threshold)
salesman = travelling_salesman(series, dist_threshold)
salesman_second_avg = travelling_salesman(second_averaged_points, dist_threshold)
second_avg_tree = tree_traversal(second_averaged_points, dist_threshold)
simplified_points = simplify_path(second_averaged_points, epsilon=0.5)
simplified_salesman = tree_traversal(simplified_points, dist_threshold)
filtered_salesman = travelling_salesman(filtered_second, dist_threshold)


# plot_segments([series], "Original Series")
# plot_segments(series_tree, "Tree Method Segments")
# plot_segments(salesman, "Travelling Salesman Method")
#
# plot_segments([averaged_points], "Averaged Points")
# plot_segments(avg_tree, "Tree Method and Averaged Points Segments")
# plot_segments(salesman_avg, "Travelling Salesman Method and Averaged Points")

plot_segments([second_averaged_points], "Second Averaged Points")
plot_segments(second_avg_tree, "Tree Method and Second Averaged Points")
plot_segments(salesman_second_avg, "Second Averaged Points and Travelling Salesman")
combined = np.vstack(series[:])
combined_rounded = np.round(combined).astype(int)

flattened = combined_rounded.flatten()

print(flattened)

# array = np.zeros((28, 28), dtype=int)
#
# for point in second_averaged_points:
#     x, y = round(point[0]), round(point[1])
#
#     if 0 <= x < 28 and 0 <= y < 28:
#         array[x, y] = 255
#
# print(array)

# plot_segments([filtered_second], "Filtered Second")
# plot_segments(filtered_salesman, "Filtered Salesman")
# plot_segments(simplified_salesman, "Simplified Points")
