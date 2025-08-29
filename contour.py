import tensorflow as tf
import numpy as np
from matplotlib import pyplot as plt
import cv2 as cv
import matplotlib
matplotlib.use('TkAgg')

dataset = tf.keras.datasets.mnist
(training_set, test_set) = dataset.load_data()
(training_images, training_labels) = training_set
(test_images, test_labels) = test_set

index = 3547


def contours(image):
    _, binary_image = cv.threshold(image, 1, 255, cv.THRESH_BINARY)
    contours, _ = cv.findContours(binary_image, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)

    print(contours)

    for i, cnt in enumerate(contours):
        if cv.contourArea(cnt) < 0:
            contours[i] = cnt[::-1]

    fig, ax = plt.subplots()
    ax.imshow(image, cmap='gray')

    coords_text = ax.text(0.01, 0.99, '', transform=ax.transAxes,
                          color='red', fontsize=12, verticalalignment='top')

    for cnt in contours:
        ax.plot(cnt[:, 0, 0], cnt[:, 0, 1], color='green', linewidth=1)

    def onclick(event):
        if event.inaxes == ax:
            x, y = int(event.xdata), int(event.ydata)
            coords_text.set_text(f'X: {x}, Y: {y}')
            fig.canvas.draw()
            print(f'You clicked on ({x}, {y})')
            pixel_value = image[y, x]
            print(pixel_value)

    fig.canvas.mpl_connect('button_press_event', onclick)
    plt.show()


contours(training_images[index])
