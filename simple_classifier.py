import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import tkinter as tk
from PIL import Image, ImageTk
from tkinter import StringVar
from scipy.optimize import linear_sum_assignment

dataset = tf.keras.datasets.mnist
(training_set, test_set) = dataset.load_data()
(training_images, training_labels) = training_set

(test_images, test_labels) = test_set

print("training images shape:", training_images.shape, "")
print("training images dtype:", training_images.dtype, "")
print("training labels shape:", training_labels.shape, "")

print("test images shape:", test_images.shape, "")
print("test images dtype:", test_images.dtype, "")
print("test labels shape:", test_labels.shape, "")


def euclidean_distance(x1, y1):
    return np.linalg.norm(x1 - y1)


def chamfer_distance(x1, y1):
    x2 = np.column_stack(np.where(x1 > 0))
    y2 = np.column_stack(np.where(y1 > 0))

    def d(p, s):
        return np.min([np.linalg.norm(p - value) for value in s])

    sum_x = np.sum([d(x, y2) for x in x2])
    sum_y = np.sum([d(y, x2) for y in y2])

    dc = (1/len(x2)) * sum_x + (1/len(y2)) * sum_y

    return dc


def chi_squared_distance(x1, y1, epsilon=1e-11):
    return 0.5 * np.sum(((x1 - y1) ** 2) / (x1 + y1 + epsilon))


training_index_1 = 208
example_image = training_images[training_index_1]

label = training_labels[training_index_1]
print("dtype:", example_image.dtype)
print("shape:", example_image.shape)
print("class label:", label)

(training_number, rows, cols) = training_images.shape
(test_number, rows, cols) = test_images.shape

model = tf.keras.Sequential([
    tf.keras.layers.Flatten(input_shape=(rows, cols)),
    tf.keras.layers.Dense(512, activation='tanh'),
    tf.keras.layers.Dense(10, activation="softmax")

])

model.compile(optimizer='adam',
              loss=tf.keras.losses.SparseCategoricalCrossentropy(),
              metrics=['accuracy'])

training_inputs = training_images / 255.0
test_inputs = test_images / 255.0

model.fit(training_inputs, training_labels, epochs=0)
test_loss, test_acc = model.evaluate(test_inputs,  test_labels, verbose=0)


def on_mouse_wheel(event):
    canvas.yview_scroll(int(-1*(event.delta/120)), "units")


def on_canvas_configure(event):
    canvas.configure(scrollregion=canvas.bbox("all"))


root = tk.Tk()
root.title('Mnist')
root.geometry('800x800')

canvas = tk.Canvas(root)
canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

scrollbar = tk.Scrollbar(root, orient=tk.VERTICAL, command=canvas.yview)
scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

canvas.configure(yscrollcommand=scrollbar.set)
canvas.bind('<Configure>', lambda e: canvas.configure(scrollregion=canvas.bbox("all")))

scrollable_frame = tk.Frame(canvas)
canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")

root.bind_all("<MouseWheel>", on_mouse_wheel)
canvas.bind('<Configure>', on_canvas_configure)

window_id = canvas.create_window((0, 0), window=scrollable_frame, anchor="n")

scrollable_frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
scrollable_frame.bind("<Configure>", lambda e: canvas.itemconfig(window_id, width=e.width))

label = tk.Label(scrollable_frame, text="MNIST Image distance calculation")
label.pack(pady=10)

selected_distance = StringVar()
selected_distance.set("Select Distance Measure")

selected_function = StringVar()
selected_function.set("Select Function")

functions = ["Distance", "Nearest Neighbor"]

options = ["Euclidean", "Chamfer", "Shape Context (Hungarian Algorithm)", "Shape Context (Chamfer)"]

image_label = None
image_label2 = None
image_label_3 = None


def shape_context_descriptor(points, nbins_r=5, nbins_theta=12, r_inner=0.05, r_outer=0.5):
    descriptors = []

    dist_matrix = np.linalg.norm(points[:, None] - points, axis=2)

    r_bins = np.logspace(np.log10(r_inner), np.log10(r_outer), nbins_r)
    theta_bins = np.linspace(-np.pi, np.pi, nbins_theta)

    for i, point in enumerate(points):

        relative_positions = points - point

        angles = np.arctan2(relative_positions[:, 1], relative_positions[:, 0])
        distances = dist_matrix[i]

        r_idx = np.digitize(distances, r_bins)
        theta_idx = np.digitize(angles, theta_bins)
        hist, _, _ = np.histogram2d(r_idx, theta_idx, bins=[nbins_r, nbins_theta])

        descriptors.append(hist.flatten())

    return np.array(descriptors)


def match_shape_context_hungarian(descriptor1, descriptor2):
    n_points1, n_points2 = len(descriptor1), len(descriptor2)

    cost_matrix = np.zeros((n_points1, n_points2))

    for i in range(n_points1):
        for j in range(n_points2):
            cost_matrix[i, j] = chi_squared_distance(descriptor1[i], descriptor2[j])

    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    return cost_matrix[row_ind, col_ind].sum()


def match_shape_context_chamfer(descriptor1, descriptor2):
    n_points1, n_points2 = len(descriptor1), len(descriptor2)

    cost_matrix = np.zeros((n_points1, n_points2))

    for i in range(n_points1):
        for j in range(n_points2):
            cost_matrix[i, j] = chi_squared_distance(descriptor1[i], descriptor2[j])

    min_dist_a_to_b = np.min(cost_matrix, axis=1)
    min_dist_b_to_a = np.min(cost_matrix, axis=0)

    matching_cost = np.mean(min_dist_a_to_b) + np.mean(min_dist_b_to_a)

    return matching_cost


def shape_context_distance_hungarian(image1, image2):
    points1 = np.column_stack(np.where(image1 > 0))
    points2 = np.column_stack(np.where(image2 > 0))
    descriptor1 = shape_context_descriptor(points1)
    descriptor2 = shape_context_descriptor(points2)

    matching_cost = match_shape_context_hungarian(descriptor1, descriptor2)

    return matching_cost


def shape_context_distance_chamfer(image1, image2):
    points1 = np.column_stack(np.where(image1 > 0))
    points2 = np.column_stack(np.where(image2 > 0))
    descriptor1 = shape_context_descriptor(points1)
    descriptor2 = shape_context_descriptor(points2)

    matching_cost = match_shape_context_chamfer(descriptor1, descriptor2)

    return matching_cost


def chamfer():
    user_input = entry.get()
    user_input_2 = entry_2.get()
    if user_input and user_input_2:
        show_image_tk(training_images[int(user_input)], training_images[int(user_input_2)], scrollable_frame)
        chamfer_dist = chamfer_distance(training_images[int(user_input)], training_images[int(user_input_2)])
        output_label.config(text="The chamfer distance is %.2f" % chamfer_dist)
    else:
        output_label.config(text="Either or both text boxes are empty")


def chamfer_nearest():
    user_input = entry.get()
    if user_input:
        min_dist = np.inf
        min_dist_2 = np.inf
        min_dist_index = 0
        min_dist_index_out = 0
        for img in range(0, 100):
            if test_labels[img] == training_labels[int(user_input)]:
                continue
            chamfer_dist = chamfer_distance(training_images[int(user_input)], test_images[img])
            if chamfer_dist < min_dist:
                min_dist = chamfer_dist
                min_dist_index_out = img
        for img2 in range(0, 100):
            if test_labels[img2] != training_labels[int(user_input)]:
                continue
            chamfer_dist = chamfer_distance(training_images[int(user_input)], test_images[img2])
            if chamfer_dist < min_dist_2:
                min_dist_2 = chamfer_dist
                min_dist_index = img2
        show_image_tk(training_images[int(user_input)], test_images[min_dist_index], scrollable_frame)
        show_image(training_images[int(min_dist_index_out)], scrollable_frame)
        output_label_2.config(text="Nearest image by Chamfer distance is at index %d" % min_dist_index)
        output_label.config(text="Nearest image by Chamfer distance out of label group index %d" % min_dist_index_out)


def euclidean_nearest():
    user_input = entry.get()
    if user_input:
        show_image(training_images[int(user_input)], scrollable_frame)
        min_dist = np.inf
        min_dist_2 = np.inf
        min_dist_index = 0
        min_dist_index_out = 0
        for img in range(0, 1000):
            if test_labels[img] == training_labels[int(user_input)]:
                continue
            euclidean_dist = euclidean_distance(training_images[int(user_input)], test_images[img])
            if euclidean_dist < min_dist:
                min_dist = euclidean_dist
                min_dist_index_out = img
        for img2 in range(0, 1000):
            if test_labels[img2] != training_labels[int(user_input)]:
                continue
            euclidean_dist = euclidean_distance(training_images[int(user_input)], test_images[img2])
            if euclidean_dist < min_dist_2:
                min_dist_2 = euclidean_dist
                min_dist_index = img2
        show_image_tk(training_images[int(user_input)], test_images[min_dist_index], scrollable_frame)
        show_image(test_images[min_dist_index_out], scrollable_frame)
        output_label_2.config(text="Nearest image by Euclidean distance is at index %d" % min_dist_index)
        output_label.config(text="Nearest image by Euclidean distance out of label group index %d" % min_dist_index_out)


def shape_context_hungarian_nearest():
    user_input = entry.get()
    if user_input:
        show_image(training_images[int(user_input)], scrollable_frame)
        min_dist = np.inf
        min_dist_2 = np.inf
        min_dist_index = 0
        min_dist_index_out = 0
        for img in range(0, 100):
            if test_labels[img] == training_labels[int(user_input)]:
                continue
            shape_context_dist = shape_context_distance_hungarian(training_images[int(user_input)], test_images[img])
            if shape_context_dist < min_dist:
                min_dist = shape_context_dist
                min_dist_index_out = img
        for img2 in range(0, 100):
            if test_labels[img2] != training_labels[int(user_input)]:
                continue
            shape_context_dist = shape_context_distance_hungarian(training_images[int(user_input)], test_images[img2])
            if shape_context_dist < min_dist_2:
                min_dist_2 = shape_context_dist
                min_dist_index = img2
        show_image_tk(training_images[int(user_input)], test_images[min_dist_index], scrollable_frame)
        show_image(test_images[min_dist_index_out], scrollable_frame)
        output_label_2.config(text="Nearest image - Shape context distance (hungarian) (in) index %d" % min_dist_index)
        output_label.config(text="Nearest image Shape context distance (hungarian) (out) index %d" % min_dist_index_out)


def shape_context_chamfer_nearest():
    user_input = entry.get()
    if user_input:
        show_image(training_images[int(user_input)], scrollable_frame)
        min_dist = np.inf
        min_dist_2 = np.inf
        min_dist_index = 0
        min_dist_index_out = 0
        for img in range(0, 100):
            if test_labels[img] == training_labels[int(user_input)]:
                continue
            shape_context_dist = shape_context_distance_chamfer(training_images[int(user_input)], test_images[img])
            if shape_context_dist < min_dist:
                min_dist = shape_context_dist
                min_dist_index_out = img
        for img2 in range(0, 100):
            if test_labels[img2] != training_labels[int(user_input)]:
                continue
            shape_context_dist = shape_context_distance_chamfer(training_images[int(user_input)], test_images[img2])
            if shape_context_dist < min_dist_2:
                min_dist_2 = shape_context_dist
                min_dist_index = img2
        show_image_tk(training_images[int(user_input)], test_images[min_dist_index], scrollable_frame)
        show_image(test_images[min_dist_index_out], scrollable_frame)
        output_label_2.config(text="Nearest image - Shape context distance (chamfer) (in) index %d" % min_dist_index)
        output_label.config(text="Nearest image Shape context distance (chamfer) (out) index %d" % min_dist_index_out)


def euclidean():
    user_input = entry.get()
    user_input_2 = entry_2.get()
    if user_input and user_input_2:
        show_image_tk(training_images[int(user_input)], training_images[int(user_input_2)], scrollable_frame)
        euclidean_dist = euclidean_distance(training_images[int(user_input)], training_images[int(user_input_2)])
        output_label.config(text="The euclidean distance is %.2f" % euclidean_dist)
    else:
        output_label.config(text="Either or both text boxes are empty")


def shape_context_hungarian():
    user_input = entry.get()
    user_input_2 = entry_2.get()
    if user_input and user_input_2:
        show_image_tk(training_images[int(user_input)], training_images[int(user_input_2)], scrollable_frame)
        image_data = training_images[int(user_input)]
        image_data_2 = training_images[int(user_input_2)]
        points1 = np.column_stack(np.where(image_data > 0))
        points2 = np.column_stack(np.where(image_data_2 > 0))
        visualize_shape_context(image_data, points1)
        visualize_shape_context(image_data_2, points2)
        sc_dist = shape_context_distance_hungarian(training_images[int(user_input)], training_images[int(user_input_2)])
        output_label.config(text="Shape context distance (HUNGARIAN) is %.2f" % sc_dist)
    else:
        output_label.config(text="Either or both text boxes are empty")


def shape_context_chamfer():
    user_input = entry.get()
    user_input_2 = entry_2.get()
    if user_input and user_input_2:
        show_image_tk(training_images[int(user_input)], training_images[int(user_input_2)], scrollable_frame)
        image_data = training_images[int(user_input)]
        image_data_2 = training_images[int(user_input_2)]
        points1 = np.column_stack(np.where(image_data > 0))
        points2 = np.column_stack(np.where(image_data_2 > 0))
        visualize_shape_context(image_data, points1)
        visualize_shape_context(image_data_2, points2)
        sc_dist = shape_context_distance_chamfer(training_images[int(user_input)], training_images[int(user_input_2)])
        output_label.config(text="Shape context distance (CHAMFER) is %.2f" % sc_dist)
    else:
        output_label.config(text="Either or both text boxes are empty")


def update_command(*args):
    if selected_function.get() == "Nearest Neighbor":
        entry_2.delete(0, tk.END)
        entry_2.config(state="disabled")
    else:
        entry_2.config(state="normal")
    if selected_function.get() == "Distance":
        if selected_distance.get() == "Chamfer":
            button.config(command=chamfer)
        elif selected_distance.get() == "Euclidean":
            button.config(command=euclidean)
        elif selected_distance.get() == "Shape Context (Hungarian Algorithm)":
            button.config(command=shape_context_hungarian)
        elif selected_distance.get() == "Shape Context (Chamfer)":
            button.config(command=shape_context_chamfer)
    elif selected_function.get() == "Nearest Neighbor":
        if selected_distance.get() == "Chamfer":
            button.config(command=chamfer_nearest)
        elif selected_distance.get() == "Euclidean":
            button.config(command=euclidean_nearest)
        elif selected_distance.get() == "Shape Context (Hungarian Algorithm)":
            button.config(command=shape_context_hungarian_nearest)
        elif selected_distance.get() == "Shape Context (Chamfer)":
            button.config(command=shape_context_chamfer_nearest)
    else:
        output_label.config(text="Invalid Dropdown Inputs")


def show_image(image_data, window):
    global image_label_3

    if image_label_3 is not None:
        image_label_3.pack_forget()

    if isinstance(image_data, np.ndarray):
        pil_image = Image.fromarray(image_data).resize((280, 280))
        img_tk: tk.PhotoImage = ImageTk.PhotoImage(pil_image)
        image_label_3 = tk.Label(window, image=img_tk)
        image_label_3.image = img_tk
        image_label_3.pack(pady=30)
        image_label_3.config(height=280, width=280)
    else:
        raise ValueError("Expected image_data to be a NumPy array")


def show_image_tk(image_data, image_data_2, window):
    global image_label
    global image_label2

    if image_label is not None:
        image_label.pack_forget()

    if image_label2 is not None:
        image_label2.pack_forget()

    pil_image = Image.fromarray(image_data).resize((280, 280))
    pil_image_2 = Image.fromarray(image_data_2).resize((280, 280))
    img_tk: tk.PhotoImage = ImageTk.PhotoImage(pil_image)
    img_tk_2: tk.PhotoImage = ImageTk.PhotoImage(pil_image_2)
    image_label = tk.Label(window, image=img_tk)
    image_label2 = tk.Label(window, image=img_tk_2)
    image_label.image = img_tk
    image_label2.image = img_tk_2
    image_label.pack(pady=30)
    image_label2.pack(pady=30)
    image_label2.config(height=280, width=280)
    image_label.config(height=280, width=280)


def visualize_shape_context(image, points, nbins_r=5, nbins_theta=12, r_inner=0.15, r_outer=1.25):
    fig, ax = plt.subplots()
    ax.imshow(image, cmap='gray')

    r_bins = np.logspace(np.log10(r_inner), np.log10(r_outer), nbins_r)
    theta_bins = np.linspace(-np.pi, np.pi, nbins_theta + 1)

    for point in range(0, len(points)-1, 10):
        point_specific = points[point]
        x, y = point_specific

        for r in r_bins:
            circle = plt.Circle((y, x), r * image.shape[0], color='blue', fill=False, linestyle='--', alpha=0.5)
            ax.add_artist(circle)

        for theta in theta_bins:
            dx = np.cos(theta) * r_bins[-1] * image.shape[0]
            dy = np.sin(theta) * r_bins[-1] * image.shape[1]
            ax.plot([y, y + dy], [x, x + dx], color='red', alpha=0.5)

        plt.show()


def overlay_image(image1, image2, opacity):
    image1 = np.stack([image1] * 4, axis=-1)
    image2 = np.stack([image2] * 4, axis=-1)

    image1 = Image.fromarray(image1.astype('uint8')).resize((280, 280)).convert('RGBA')
    image2 = Image.fromarray(image2.astype('uint8')).resize((280, 280)).convert('RGBA')

    for x in range(image1.width):
        for y in range(image1.height):
            r, g, b, a = image1.getpixel((x, y))
            image1.putpixel((x, y), (0, 0, 255, a))

    image2_with_opacity = Image.new("RGBA", image2.size)
    for x in range(image2.width):
        for y in range(image2.height):
            r, g, b, a = image2.getpixel((x, y))
            image2_with_opacity.putpixel((x, y), (255, 0, 0, int(a * opacity)))

    overlay = Image.new("RGBA", image1.size)
    overlay.paste(image1, (0, 0))
    overlay.paste(image2_with_opacity, (0, 0), image2_with_opacity)

    return np.array(overlay)


def on_overlay():
    user_input = entry.get()
    user_input_2 = entry_2.get()
    if user_input and user_input_2:
        index1 = int(user_input)
        index2 = int(user_input_2)

        if index1 < len(training_images) and index2 < len(training_images):
            img1 = training_images[index1]
            img2 = training_images[index2]
            overlaid_image = overlay_image(img1, img2, opacity=0.75)
            show_image(overlaid_image, scrollable_frame)
        else:
            output_label.config(text="Invalid image index.")
    else:
        output_label.config(text="Either or both text boxes are empty")


# min_index = 0
# count = 0
# for pic in range(0, 100):
#     test_image = test_images[pic]
#     min_dist = np.inf
#     for compare in range(0, 100):
#         euclidean_dist = chamfer_distance(test_image, training_images[compare])
#         if euclidean_dist < min_dist:
#             min_dist = euclidean_dist
#             min_index = compare
#     if test_labels[pic] == training_labels[min_index]:
#         count += 1
#     else:
#         print(test_labels[pic], training_labels[min_index])
#         print(pic, min_index)
#         plt.imshow(test_image, cmap='gray')
#         plt.show()
#         plt.imshow(training_images[min_index], cmap='gray')
#         plt.show()
# print(count)


entry = tk.Entry(scrollable_frame, width=10, justify='center')
entry.pack(pady=10)
entry_2 = tk.Entry(scrollable_frame, width=10, justify='center')
entry_2.pack(pady=10)

dropdown = tk.OptionMenu(scrollable_frame, selected_distance, *options)
dropdown.pack(pady=10)

selected_distance.trace("w", update_command)

dropdown2 = tk.OptionMenu(scrollable_frame, selected_function, *functions)
dropdown2.pack(pady=10)

selected_function.trace("w", update_command)

button = tk.Button(scrollable_frame, text="Click", command=update_command)
button.pack(pady=10)

overlay_button = tk.Button(scrollable_frame, text="Overlay", command=on_overlay)
overlay_button.pack(pady=10)

exit_button = tk.Button(scrollable_frame, text="Exit", command=root.quit)
exit_button.pack(pady=10)

output_label = tk.Label(scrollable_frame, text="")
output_label.pack(pady=10)
output_label_2 = tk.Label(scrollable_frame, text="")
output_label_2.pack(pady=10)
output_label.config(text="\nTest Accuracy (neural network learning stage): {:.2f}%".format(test_acc * 100))

root.mainloop()
