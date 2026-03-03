import numpy as np

np.random.seed(42)

scores = np.random.randint(50, 101, size=(5,4))

print("Scores\n",scores)

print("\n scores of 3rd student in 2nd subject:",scores[2,1])

print("\n All scores of last two students:", scores[-2:])

print("\n first 3 students in subjects 2 and 3 :", scores[:3, 1:3])


col_mean = np.round(scores.mean(axis=0), 2)
print("\n Column-wise mean:", col_mean)


curve=np.array([5, 3, 7, 2])
curved_scores = np.clip(scores + curve, 0, 100)

print("\n Curved scores:\n", curved_scores)

row_max = curved_scores.max(axis=1)
print("\nRow-wise max:", row_max)

row_min = curved_scores.min(axis=1, keepdims=True)
row_max = curved_scores.max(axis=1, keepdims=True)

normalized = (curved_scores - row_min) / (row_max - row_min)

print("\nNormalized Scores:\n", normalized)


max_index = np.unravel_index(np.argmax(normalized), normalized.shape)
print("\nHighest normalized value at (student_index, subject_index):", max_index)

above_90 = curved_scores[curved_scores > 90]
print("\nScores strictly above 90:", above_90)
