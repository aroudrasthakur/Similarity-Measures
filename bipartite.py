import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment

image_1 = np.zeros((20, 20), dtype=np.uint8)
for i in range(0, 20, 2):
    image_1[i, 15] = 255

image_2 = np.zeros((20, 20), dtype=np.uint8)
for i in range(0, 20, 2):
    image_2[i, 4] = 255

image_3 = np.zeros((20, 20), dtype=np.uint8)
for i in range(0, 20, 4):
    image_3[i, 14] = 255
for j in range(2, 20, 4):
    image_3[j, 16] = 255


def extract_coordinates(image):
    return np.column_stack(np.where(image > 0))


coords_1 = extract_coordinates(image_1)
coords_2 = extract_coordinates(image_2)
coords_3 = extract_coordinates(image_3)


def compute_cost_matrix(coords1, coords2):
    return cdist(coords1, coords2, metric='euclidean')


# cost_matrix_1_2 = compute_cost_matrix(coords_1, coords_2)
# cost_matrix_1_3 = compute_cost_matrix(coords_1, coords_3)
#
# row_ind_1_2, col_ind_1_2 = linear_sum_assignment(cost_matrix_1_2)
# row_ind_1_3, col_ind_1_3 = linear_sum_assignment(cost_matrix_1_3)
#
# cost_1_2 = cost_matrix_1_2[row_ind_1_2, col_ind_1_2].sum()
# cost_1_3 = cost_matrix_1_3[row_ind_1_3, col_ind_1_3].sum()
#
# print("Cost 1 -> 2:", cost_1_2)
# print("Cost 1 -> 3:", cost_1_3)
#
# if cost_1_2 <= cost_1_3:
#     print("Image 2 is closer to image 1 than Image 3")
# else:
#     print("Image 3 is closer to image 1 than Image 2")

plt.imshow(image_1, cmap="gray")
plt.title("Image 1", fontweight="bold")
plt.axis('off')
plt.show()

plt.imshow(image_2, cmap="gray")
plt.title("Image 2", fontweight="bold")
plt.axis('off')
plt.show()

plt.imshow(image_3, cmap="gray")
plt.title("Image 3", fontweight="bold")
plt.axis("off")
plt.show()