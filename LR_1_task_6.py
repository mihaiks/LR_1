import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)
from utilities import visualize_classifier

# Вхідний файл, який містить дані
input_file = 'data_multivar_nb.txt'

# Завантаження даних із вхідного файлу
data = np.loadtxt(input_file, delimiter=',')
X, y = data[:, :-1], data[:, -1]

# Розбивка даних на навчальний (80%) та тестовий (20%) набори
# (те саме розбиття, що й для наївного байєсівського класифікатора)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=3)

# Моделі для порівняння
models = {
    'SVM (RBF kernel)': SVC(kernel='rbf', C=1.0, gamma='scale'),
    'Naive Bayes': GaussianNB(),
}

num_folds = 3
results = {}

for name, model in models.items():
    # Тренування та прогноз на тестовому наборі (з вимірюванням часу)
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    t1 = time.perf_counter()
    y_test_pred = model.predict(X_test)
    t2 = time.perf_counter()

    print('=' * 50)
    print(name)
    print('=' * 50)
    print('Training time  : %.2f ms' % (1000 * (t1 - t0)))
    print('Prediction time: %.2f ms' % (1000 * (t2 - t1)))
    print('Test set (20%):')
    print('  Accuracy :', round(100 * accuracy_score(y_test, y_test_pred), 2), '%')
    print('  Precision:', round(100 * precision_score(y_test, y_test_pred, average='weighted'), 2), '%')
    print('  Recall   :', round(100 * recall_score(y_test, y_test_pred, average='weighted'), 2), '%')
    print('  F1       :', round(100 * f1_score(y_test, y_test_pred, average='weighted'), 2), '%')
    print('Confusion matrix:')
    print(confusion_matrix(y_test, y_test_pred))
    print(classification_report(y_test, y_test_pred, digits=3))

    # Потрійна перехресна перевірка на всіх даних
    scores = {}
    for metric in ['accuracy', 'precision_weighted', 'recall_weighted', 'f1_weighted']:
        values = cross_val_score(model, X, y, scoring=metric, cv=num_folds)
        scores[metric] = 100 * values.mean()
    results[name] = scores
    print('Cross-validation (cv=%d):' % num_folds)
    print('  Accuracy : ' + str(round(scores['accuracy'], 2)) + '%')
    print('  Precision: ' + str(round(scores['precision_weighted'], 2)) + '%')
    print('  Recall   : ' + str(round(scores['recall_weighted'], 2)) + '%')
    print('  F1       : ' + str(round(scores['f1_weighted'], 2)) + '%')
    print()

    # Візуалізація меж класифікатора на тестових даних
    visualize_classifier(model, X_test, y_test, name + ' (test set)')

# Підсумкова таблиця порівняння
print('Comparison (cross-validation, %):')
print('%-18s %9s %10s %8s %8s' % ('Model', 'Accuracy', 'Precision', 'Recall', 'F1'))
for name, s in results.items():
    print('%-18s %9.2f %10.2f %8.2f %8.2f' % (
        name, s['accuracy'], s['precision_weighted'],
        s['recall_weighted'], s['f1_weighted']))

# Які точки обидві моделі класифікують неправильно (на всіх даних)
for name, model in models.items():
    model.fit(X, y)
    wrong = np.where(model.predict(X) != y)[0]
    print('%s - misclassified points (index, x, true class):' % name,
          [(int(i), (float(X[i, 0]), float(X[i, 1])), int(y[i])) for i in wrong])
