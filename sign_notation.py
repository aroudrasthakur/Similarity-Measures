import numpy as np
import scipy.io.matlab as mat
import matplotlib.pyplot as plt


class sign_info:
    label = None  # class label, int
    signer = None  # ID of the person who produced the sign, int
    gloss = None  # string, information about the meaning of the sign
    nhands = None  # 1 for one-handed signs, 2 for 2-handed signs

    dom = None  # 2D numpy array of ints.
    # dom[i] is the location of the bounding box
    # of the dominant hand in frame i, expressed by
    # [left_col, top_row, width, height]
    ndom = None  # similar format as dom, but for non-dominant hand
    # It is left empty if nhands = 1
    face = None  # numpy array of 4 numbers: [left_col, top_row, width, height]
    # It describes the position of the face (assumed ) to
    # not move through the duration of the sign.


# (data, keys) = load_annotations(filename)
def load_annotations(filename):
    data_raw = mat.loadmat(filename)
    data = data_raw["data"][0, 0]
    keys = data.dtype.fields.keys()

    return (data, list(keys))


# data = load_handface(filename)
def load_handface(filename):
    data_raw = mat.loadmat(filename)
    data = data_raw["handface"]

    return data


# info = sign_data(index, annotations, handface)
# Returns information about the sign with the specific index.
def sign_data(index, annotations, handface):
    info = sign_info()
    info.label = annotations["id"][index, 0]
    info.signer = annotations["signer_id"][index, 0]
    sign_type = annotations["type"][index, 0]
    info.nhands = 1 if (sign_type == 1) else 2
    info.gloss = annotations["lexicon"][index, 0]

    info.dom = handface[index, 0]
    info.ndom = handface[index, 1]
    info.face = handface[index, 2]

    return info


# box is a numpy array containing left, top, width, height.
def draw_box(box):
    box = box.astype(float)
    left = box[0, 0]
    top = box[0, 1]
    width = box[0, 2]
    height = box[0, 3]

    right = left + width - 1
    bottom = top - height + 1
    xs = [left, right, right, left, left]
    ys = [top, top, bottom, bottom, top]
    plt.plot(xs, ys, "-or")


# positions is either class_info.dom or class_info.ndom
# we return a numpy 2D array, with same rows as positions,
# and two columns, containing the center of the bounding box at each frame.
def get_centers(positions):
    positions = positions.astype(float)
    lefts = positions[:, 0]
    tops = positions[:, 1]
    widths = positions[:, 2]
    heights = positions[:, 3]

    rights = lefts + widths - 1
    bottoms = tops + heights - 1

    (frames, _) = positions.shape
    result = np.zeros((frames, 2))
    result[:, 0] = (lefts + rights) / 2
    result[:, 1] = (tops + bottoms) / 2

    return result


def draw_sign(info):
    centers = get_centers(info.dom)
    plt.plot(centers[:, 0], centers[:, 1], "o-b")

    if (info.nhands == 2):
        centers = get_centers(info.ndom)
        plt.plot(centers[:, 0], centers[:, 1], "o-r")

    draw_box(info.face)


directory = ""
ann_filename = directory + "annotation_lb1113.mat"
hf_filename = directory + "handface_manual_lb1113.mat"

(lb_ann, ann_keys) = load_annotations(ann_filename)
lb_hf = load_handface(hf_filename)

info = sign_data(618, lb_ann, lb_hf)
draw_sign(info)
print(info.gloss, info.nhands)

plt.figure()
info = sign_data(1082, lb_ann, lb_hf)
draw_sign(info)
print(info.gloss, info.nhands)