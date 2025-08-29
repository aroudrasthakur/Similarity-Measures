import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import tensorflow as tf
matplotlib.use('TkAgg')

dataset = tf.keras.datasets.mnist
(training_set, test_set) = dataset.load_data()
(training_images, training_labels) = training_set
(test_images, test_labels) = test_set


def show_image(image):
    plt.imshow(image, cmap='gray')
    plt.show()


def parse_asl_file(filepath):
    objects = []
    with open(filepath, 'r') as f:
        current_object = {}
        reading_trajectory = False

        for line in f:
            line = line.strip()
            if line.startswith("object ID"):
                if current_object:
                    objects.append(current_object)
                object_id = int(line.split(":")[1].strip())
                current_object = {'object_id': object_id, 'trajectory': []}
                reading_trajectory = False
            elif line.startswith("class label"):
                current_object['class_label'] = line.split(":")[1].strip()
            elif line.startswith("dominant hand trajectory"):
                reading_trajectory = True
            elif reading_trajectory and line:
                if line.startswith("-------------------------------------------------"):
                    continue
                point = list(map(float, line.split()))
                current_object['trajectory'].append(point)
            elif line.startswith("sign meaning"):
                current_object['sign'] = line.split(":")[1].strip()
        if current_object:
            objects.append(current_object)
    return objects


def plot_matched_trajectories(series1, series2, path, test_sign, train_sign, title):
    series1 = np.array(series1)
    series2 = np.array(series2)
    is_1d = series1.ndim == 1 or series2.ndim == 1

    fig, ax = plt.subplots(figsize=(10, 8))
    drawn_lines = {}

    if is_1d:
        scatter1 = ax.scatter(range(len(series1)), series1, c='blue', label=f"{test_sign} : test")
        scatter2 = ax.scatter(range(len(series2)), series2, c='red', label=f"{train_sign} : train")
        ax.plot(series1, 'b-')
        ax.plot(series2, 'r-')
        ax.set_xlabel('Time Index')
        ax.set_ylabel('Value')
    else:
        scatter1 = ax.scatter(series1[:, 0], series1[:, 1], c='blue', label=f"{test_sign} : test")
        scatter2 = ax.scatter(series2[:, 0], series2[:, 1], c='red', label=f"{train_sign} : train")
        ax.plot(series1[:, 0], series1[:, 1], 'b-')
        ax.plot(series2[:, 0], series2[:, 1], 'r-')
        ax.set_xlabel('X Coordinate')
        ax.set_ylabel('Y Coordinate')

    ax.legend()
    ax.set_title(title)

    def on_click(event):
        if event.inaxes != ax:
            return

        click_coords = (event.xdata, event.ydata)
        threshold = 0.05
        nearest_idx_1 = -1
        nearest_idx_2 = -1
        nearest_dist_1 = float('inf')
        nearest_dist_2 = float('inf')

        if is_1d:
            points_1 = np.column_stack((range(len(series1)), series1))
            points_2 = np.column_stack((range(len(series2)), series2))
        else:
            points_1 = series1
            points_2 = series2

        # Find the nearest point in series 1
        for i, pt in enumerate(points_1):
            dist = np.linalg.norm(np.array(click_coords) - np.array(pt))
            if dist < nearest_dist_1 and dist < threshold:
                nearest_idx_1 = i
                nearest_dist_1 = dist

        for i, pt in enumerate(points_2):
            dist = np.linalg.norm(np.array(click_coords) - np.array(pt))
            if dist < nearest_dist_2 and dist < threshold:
                nearest_idx_2 = i
                nearest_dist_2 = dist

        if nearest_idx_1 == -1 and nearest_idx_2 == -1:
            return

        if nearest_idx_1 != -1:
            for i1, i2 in path:
                if i1 - 1 == nearest_idx_1:
                    key = (i1 - 1, i2 - 1)
                    if key in drawn_lines:
                        drawn_lines[key].remove()
                        del drawn_lines[key]
                        fig.canvas.draw()
                        return

                    if is_1d:
                        line, = ax.plot([i1 - 1, i2 - 1], [series1[i1 - 1], series2[i2 - 1]], 'k--', lw=2)
                    else:
                        p1 = series1[i1 - 1]
                        p2 = series2[i2 - 1]
                        line, = ax.plot([p1[0], p2[0]], [p1[1], p2[1]], 'k--', lw=2)

                    drawn_lines[key] = line
                    fig.canvas.draw()
                    return

                elif i2 - 1 == nearest_idx_1:
                    key = (i1 - 1, i2 - 1)
                    if key in drawn_lines:
                        drawn_lines[key].remove()
                        del drawn_lines[key]
                        fig.canvas.draw()
                        return

                    if is_1d:
                        line, = ax.plot([i1 - 1, i2 - 1], [series1[i1 - 1], series2[i2 - 1]], 'k--', lw=2)
                    else:
                        p1 = series1[i1 - 1]
                        p2 = series2[i2 - 1]
                        line, = ax.plot([p1[0], p2[0]], [p1[1], p2[1]], 'k--', lw=2)

                    drawn_lines[key] = line
                    fig.canvas.draw()
                    return

        if nearest_idx_2 != -1:
            for i1, i2 in path:
                if i1 - 1 == nearest_idx_2:
                    key = (i1 - 1, i2 - 1)
                    if key in drawn_lines:
                        drawn_lines[key].remove()
                        del drawn_lines[key]
                        fig.canvas.draw()
                        return

                    if is_1d:
                        line, = ax.plot([i1 - 1, i2 - 1], [series1[i1 - 1], series2[i2 - 1]], 'k--', lw=2)
                    else:
                        p1 = series1[i1 - 1]
                        p2 = series2[i2 - 1]
                        line, = ax.plot([p1[0], p2[0]], [p1[1], p2[1]], 'k--', lw=2)

                    drawn_lines[key] = line
                    fig.canvas.draw()
                    return

                elif i2 - 1 == nearest_idx_2:
                    key = (i1 - 1, i2 - 1)
                    if key in drawn_lines:
                        drawn_lines[key].remove()
                        del drawn_lines[key]
                        fig.canvas.draw()
                        return

                    if is_1d:
                        line, = ax.plot([i1 - 1, i2 - 1], [series1[i1 - 1], series2[i2 - 1]], 'k--', lw=2)
                    else:
                        p1 = series1[i1 - 1]
                        p2 = series2[i2 - 1]
                        line, = ax.plot([p1[0], p2[0]], [p1[1], p2[1]], 'k--', lw=2)

                    drawn_lines[key] = line
                    fig.canvas.draw()
                    return

    fig.canvas.mpl_connect('button_press_event', on_click)
    plt.show()


# ---------------------------------------------------------------------------------------------------------------------


def circular_dynamic_time_warping(series1, series2):
    n, m = len(series1), len(series2)

    min_matrix = []
    min_cost = np.inf
    best_start_i, best_start_j = 0, 0
    best_dtw_matrix = None

    for start_i in range(n):
        for start_j in range(m):
            dtw_matrix = np.full((n + 1, m + 1), np.inf)
            dtw_matrix[0, 0] = 0

            for i in range(1, n + 1):
                for j in range(1, m + 1):
                    idx1 = (start_i + i - 1) % n
                    idx2 = (start_j + j - 1) % m

                    cost = np.linalg.norm(np.array(series1[idx1]) - np.array(series2[idx2]))

                    dtw_matrix[i, j] = cost + min(
                        dtw_matrix[i - 1, j],
                        dtw_matrix[i, j - 1],
                        dtw_matrix[i - 1, j - 1]
                    )

            if dtw_matrix[n, m] < min_cost:
                min_matrix = dtw_matrix
                min_cost = dtw_matrix[n, m]
                best_start_i, best_start_j = start_i, start_j
                best_dtw_matrix = dtw_matrix.copy()

    i, j = n, m
    path = [(i, j)]

    while i > 0 or j > 0:
        if i == 0:
            j -= 1
        elif j == 0:
            i -= 1
        else:
            costs = [
                best_dtw_matrix[i - 1, j],  # Insertion
                best_dtw_matrix[i, j - 1],  # Deletion
                best_dtw_matrix[i - 1, j - 1]  # Match
            ]
            direction = np.argmin(costs)

            if direction == 0:
                i -= 1
            elif direction == 1:
                j -= 1
            else:
                i -= 1
                j -= 1

        if i >= 0 and j >= 0:
            path.append((i, j))

    path.reverse()

    aligned_path = []
    for i, j in path:
        if i > 0 and j > 0:
            idx1 = (best_start_i + i - 1) % n
            idx2 = (best_start_j + j - 1) % m
            aligned_path.append((idx1, idx2))

    return min_cost, aligned_path, best_start_i, best_start_j, min_matrix


def dynamic_time_warping(series1, series2):
    n, m = len(series1), len(series2)
    dtw_matrix = np.zeros((n + 1, m + 1))
    for i in range(1, n + 1):
        dtw_matrix[i, 0] = np.inf
    for j in range(1, m + 1):
        dtw_matrix[0, j] = np.inf
    dtw_matrix[0, 0] = 0

    for i in range(1, n+1):
        for j in range(1, m+1):
            cost = np.linalg.norm(np.array(series1[i-1]) - np.array(series2[j-1]))
            dtw_matrix[i, j] = cost + np.min([dtw_matrix[i-1, j], dtw_matrix[i, j-1], dtw_matrix[i-1, j-1]])

    i, j = n, m
    path = [(i, j)]
    while i > 0 and j > 0:
        if i == 0:
            j -= 1
        elif j == 0:
            i -= 1
        else:
            direction = np.argmin([dtw_matrix[i - 1, j], dtw_matrix[i, j - 1], dtw_matrix[i - 1, j - 1]])
            if direction == 0:
                i -= 1
            elif direction == 1:
                j -= 1
            else:
                i -= 1
                j -= 1
        path.append((i, j))

    path.reverse()

    return dtw_matrix[n, m], dtw_matrix, path


series_training_15fr = [
    [-0.735782, 0.598377],
    [-0.735782, 0.616107],
    [-0.735782, 0.655998],
    [-0.740214, 0.673728],
    [-0.718052, 0.580647]
]

series_testing_15fr = [
    [-0.350276, 0.304588],
    [-0.340123, 0.294435],
    [-0.370582, 0.279206],
    [-0.365506, 0.279206],
    [-0.335047, 0.233518],
    [-0.350276, 0.223365],
    [-0.329970, 0.223365],
]

file1 = 'asl_training.txt'
file2 = 'asl_test.txt'

training = parse_asl_file(file1)
testing = parse_asl_file(file2)

index = 1

dtw, matrix, path = dynamic_time_warping(training[index]['trajectory'], testing[index]['trajectory'])
print(dtw, path)
# print(matrix)
plot_matched_trajectories(training[index]['trajectory'], testing[index]['trajectory'], path, training[index]['sign'],
                          testing[index]['sign'], "DTW")

dtw2, path2, _, _, matrix2 = circular_dynamic_time_warping(training[index]['trajectory'], testing[index]['trajectory'])
print(dtw2, path2)
# print(matrix2)
plot_matched_trajectories(training[index]['trajectory'], testing[index]['trajectory'], path2, training[index]['sign'],
                          testing[index]['sign'], "DTW")

# dtw, matrix, path = dynamic_time_warping(series_training_15fr, series_testing_15fr)
# plot_matched_trajectories(series_training_15fr, series_testing_15fr, path, "15fr", "15fr", "DTW")
