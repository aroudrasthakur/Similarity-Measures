import numpy as np

array_word1 = []
array_word2 = []
array_edit = []


def delete(matrix, i, j):
    return matrix[i-1][j]


def insert(matrix, i, j):
    return matrix[i][j-1]


def substitute(matrix, i, j):
    return matrix[i-1][j-1]


def edit_distance(word1, word2):
    len_w1 = len(word1)
    len_w2 = len(word2)

    matrix = np.zeros((len_w1 + 1, len_w2 + 1), dtype=int)

    for i in range(0, len_w1 + 1):
        matrix[i][0] = i
    for j in range(0, len_w2 + 1):
        matrix[0][j] = j

    for i in range(1, len_w1 + 1):
        for j in range(1, len_w2 + 1):
            if word1[i - 1] == word2[j - 1]:
                matrix[i][j] = matrix[i-1][j-1]
            else:
                matrix[i][j] = 1 + min(delete(matrix, i, j), insert(matrix, i, j), substitute(matrix, i, j))

    return matrix[len_w1][len_w2], matrix


first_word = input("Word 1: ")
first_word = first_word.lower()
second_word = input("Word 2: ")
second_word = second_word.lower()

distance, matrix = edit_distance(first_word, second_word)

len_w1 = len(first_word)
len_w2 = len(second_word)

i, j = len_w1, len_w2

while i > 0 or j > 0:
    if i > 0 and i > 0 and first_word[i - 1] == second_word[j - 1]:
        array_word1.append(first_word[i - 1])
        array_word2.append(second_word[j - 1])
        array_edit.append(".")
        i -= 1
        j -= 1
    elif i > 0 and (j == 0 or matrix[i][j] == matrix[i - 1][j] + 1):
        array_word1.append(first_word[i - 1])
        array_word2.append("-")
        array_edit.append("x")
        i -= 1
    elif j > 0 and (i == 0 or matrix[i][j] == matrix[i][j - 1] + 1):
        array_word1.append("-")
        array_word2.append(second_word[j - 1])
        array_edit.append("x")
        j -= 1
    else:
        array_word1.append(first_word[i - 1])
        array_word2.append(second_word[j - 1])
        array_edit.append("x")
        i -= 1
        j -= 1

array_word1.reverse()
array_word2.reverse()
array_edit.reverse()

print(' '.join(array_word1))
print(' '.join(array_word2))
print(' '.join(array_edit))
print(matrix)
print("\n Edit Distance is:", distance)
