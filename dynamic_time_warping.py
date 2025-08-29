import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import time


dataset = tf.keras.datasets.mnist
(training_set, test_set) = dataset.load_data()
(training_images, training_labels) = training_set
(test_images, test_labels) = test_set

test_indices = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27,
                28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53,
                54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 66, 68, 69, 70, 71, 72, 73, 75, 76, 77, 78, 81, 82, 84, 87,
                88, 90, 91, 92, 98, 101, 102, 106, 110, 119, 120, 126, 127, 128, 134, 146, 177, 179, 181, 184]


def show_image(image):
    plt.imshow(image, cmap='gray')
    plt.show()


def nearest_neighbor_mnist(testing, training, testing_labels, train_labels):
    correct = 0
    start_time = time.time()
    for test_mnist in test_indices:
        print(test_mnist)
        min_dist = np.inf
        min_index = -1
        testing_mnist = np.column_stack(np.where(testing[test_mnist] > 0)) 
        for train in range(0, 200):
            training_mnist = np.column_stack(np.where(training[train] > 0))
            distance, _, path_mnist = dynamic_time_warping(testing_mnist, training_mnist)
            if distance < min_dist:
                min_dist = distance
                min_index = train
        if testing_labels[test_mnist] == train_labels[min_index]:
            correct += 1
        # show_image(testing[test])
        # show_image(training[min_index])
        # training_mnist_final = np.column_stack(np.where(training[min_index] > 0))
        # plot_matched_trajectories(testing_mnist, training_mnist_final, path_mnist,
        # 'TEST', 'TRAINING', 'DTW Matched Trajectories')
        # print(f"DTW Matched Nearest Distance is: {distance}")
    print(correct)
    end_time = time.time()
    print(end_time - start_time)
    print("Time per image: ", (end_time - start_time) / 30)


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


def dynamic_time_warping_back(series1, series2, start_i, start_j):
    n, m = len(series1), len(series2)
    dtw_matrix = np.full((n + 1, m + 1), np.inf, dtype=float)
    dtw_matrix[0, 0] = 0.0

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = np.linalg.norm(np.array(series1[i - 1]) - np.array(series2[j - 1]))
            dtw_matrix[i, j] = cost + min(float(dtw_matrix[i - 1, j]), float(dtw_matrix[i, j - 1]),
                                          float(dtw_matrix[i - 1, j - 1]))

    # Forward and backward path tracing
    def trace_path(i, j, end_i, end_j, reverse=False):
        path = [(i, j)]
        while (i, j) != (end_i, end_j):
            if i == 0:
                j -= 1
            elif j == 0:
                i -= 1
            else:
                neighbors = [float(dtw_matrix[i - 1, j]), float(dtw_matrix[i, j - 1]), float(dtw_matrix[i - 1, j - 1])]
                direction = np.argmin(neighbors)
                if direction == 0:
                    i -= 1
                elif direction == 1:
                    j -= 1
                else:
                    i -= 1
                    j -= 1
            path.append((i, j))
        if reverse:
            path.reverse()
        return path

    backward_path = trace_path(start_i, start_j, 0, 0, reverse=True)
    forward_path = trace_path(start_i, start_j, n, m)
    combined_path = backward_path[:-1] + forward_path  # Merge paths while avoiding duplicate middle point

    return dtw_matrix[start_i, start_j], dtw_matrix, combined_path


def plot_matched_trajectories(series1, series2, path, test_sign, train_sign, title):
    series1 = np.array(series1)
    series2 = np.array(series2)

    is_1d = series1.ndim == 1 or series2.ndim == 1

    plt.figure(figsize=(10, 8))

    if is_1d:
        plt.plot(series1, 'b-', label=f"{test_sign} : test")
        plt.scatter(range(len(series1)), series1, c='blue')

        plt.plot(series2, 'r-', label=f"{train_sign} : train")
        plt.scatter(range(len(series2)), series2, c='red')

        for (i, j) in path:
            if 0 < i <= len(series1) and 0 < j <= len(series2):
                plt.plot([i - 1, j - 1], [series1[i - 1], series2[j - 1]], 'k--', lw=1)

        plt.xlabel('Time Index')
        plt.ylabel('Value')

    else:
        plt.plot(series1[:, 0], series1[:, 1], 'b-', label=f"{test_sign} : test")
        plt.scatter(series1[:, 0], series1[:, 1], c='blue')

        plt.plot(series2[:, 0], series2[:, 1], 'r-', label=f"{train_sign} : train")
        plt.scatter(series2[:, 0], series2[:, 1], c='red')
        for (i, j) in path:
            if 0 < i <= len(series1) and 0 < j <= len(series2):
                plt.plot([series1[i-1, 0], series2[j-1, 0]], [series1[i-1, 1], series2[j-1, 1]], 'k--', lw=1)

        plt.xlabel('X Coordinate')
        plt.ylabel('Y Coordinate')

    plt.legend()
    plt.title(title)
    plt.show()


def nearest_neighbor_accuracy(training_list, test_list):
    # ASSIGN NUMBER OF TEST IMAGES
    test_object_number = 1

    count = 0
    test_c = 0
    for test in test_list:
        min_dist = np.inf
        best_path = None
        nearest_neighbor_label = None
        sign = None
        test_c += 1
        traj = None
        count = 0
        for train in training_list:
            if train['class_label'] == test['class_label']:
                count += 1
                label_distance, _, path = dynamic_time_warping(test['trajectory'], train['trajectory'])
                title = f"DTW Matched Trajectories (Correct Labels) {count}"
                temp_traj = train['trajectory']
                plot_matched_trajectories(test['trajectory'], temp_traj, path, test['sign'], train['sign'], title)
                print(f"Distance between same labels is (Object ID: {train['object_id']}): ", label_distance)
            distance, matrix, path = dynamic_time_warping(test['trajectory'], train['trajectory'])
            if distance < min_dist:
                min_dist = distance
                best_path = path
                nearest_neighbor_label = train['class_label']
                sign = train['sign']
                traj = train['trajectory']

        is_correct = nearest_neighbor_label == test['class_label']
        count += is_correct
        print("Distance between nearest neighbor is:", min_dist)
        print(f"Test object {test['object_id']} classified as {nearest_neighbor_label}, "
              f"actual: {test['class_label']}, correct: {is_correct}")
        print("Actual sign is", test['sign'], "while identified as", sign)
        title = "DTW Matched Trajectories (Nearest Neighbor)"
        plot_matched_trajectories(test['trajectory'], traj, best_path, test['sign'], sign, title)

        if test_c >= test_object_number:
            break

    accuracy = (count / len(test_list)) * 100
    return accuracy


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

#
# x = np.linspace(0, 2 * np.pi, 100)
# series_first = np.column_stack((x, np.sin(x)))
# series_second = np.column_stack((x, np.sin(x + 0.2)))
#
# series_third = np.sin(x)
# series_fourth = np.sin(x + 0.2)
#
# distance_1_2, _, path_1_2 = dynamic_time_warping(series_first, series_second)
# distance_2_1, _, path_2_1 = dynamic_time_warping(series_second, series_first)
#
# distance_3_4, _, path_3_4 = dynamic_time_warping(series_third, series_fourth)
# distance_4_3, _, path_4_3 = dynamic_time_warping(series_fourth, series_third)
#
# print(f"DTW distance (series1 to series2): {distance_1_2}")
# print(f"DTW distance (series2 to series1): {distance_2_1}")
# print(f"DTW distance (series3 to series4): {distance_3_4}")
# print(f"DTW distance (series4 to series3): {distance_4_3}")
#
# if np.isclose(distance_1_2, distance_2_1):
#     print("Symmetry check passed")
# else:
#     print("Symmetry check failed")
#
# plot_matched_trajectories(series_first, series_second, path_1_2, 'Sine Wave', 'Shifted Sine Wave',
# 'DTW Matched Trajectories (Sine Waves)')
# plot_matched_trajectories(series_third, series_fourth, path_3_4, 'Sine Wave 1D', 'Shifted Sine Wave 1D',
# 'DTW Matched Trajectories (Sine Waves 1D)')

file1 = 'asl_training.txt'
file2 = 'asl_test.txt'

training = parse_asl_file(file1)
testing = parse_asl_file(file2)

index = 27

# dtw, matrix, path = dynamic_time_warping(training[index]['trajectory'], testing[index]['trajectory'])
# plot_matched_trajectories(training[index]['trajectory'], testing[index]['trajectory'], path, training[index]['sign'], testing[index]['sign'], "DTW")
# print(dtw)
# print(path)

# final_accuracy = nearest_neighbor_accuracy(training, testing)
# print("%.2f" % final_accuracy)
