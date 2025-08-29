import tensorflow as tf
import matplotlib.pyplot as plt

dataset = tf.keras.datasets.mnist
(training_set, test_set) = dataset.load_data()
(training_images, training_labels) = training_set
(test_images, test_labels) = test_set

training_image = 24
test_image = 3049


def show_image(image_show):
    plt.imshow(image_show, cmap='gray')
    plt.show()


show_image(training_images[training_image])
show_image(test_images[test_image])
