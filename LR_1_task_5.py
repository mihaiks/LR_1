import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (confusion_matrix, accuracy_score, recall_score,
                             precision_score, f1_score, roc_curve, roc_auc_score)

# Завантаження даних: фактичні мітки та ймовірності двох моделей
df = pd.read_csv('data_metrics.csv')
print(df.head())

# Перетворення ймовірностей на передбачені мітки (поріг 0.5)
thresh = 0.5
df['predicted_RF'] = (df.model_RF >= 0.5).astype('int')
df['predicted_LR'] = (df.model_LR >= 0.5).astype('int')
print(df.head())

# ---------------------------------------------------------------
# Матриця помилок (confusion_matrix)
# ---------------------------------------------------------------
print('\nconfusion_matrix (sklearn), RF:')
print(confusion_matrix(df.actual_label.values, df.predicted_RF.values))


def find_TP(y_true, y_pred):
    # counts the number of true positives (y_true = 1, y_pred = 1)
    return sum((y_true == 1) & (y_pred == 1))


def find_FN(y_true, y_pred):
    # counts the number of false negatives (y_true = 1, y_pred = 0)
    return sum((y_true == 1) & (y_pred == 0))


def find_FP(y_true, y_pred):
    # counts the number of false positives (y_true = 0, y_pred = 1)
    return sum((y_true == 0) & (y_pred == 1))


def find_TN(y_true, y_pred):
    # counts the number of true negatives (y_true = 0, y_pred = 0)
    return sum((y_true == 0) & (y_pred == 0))


print('\nTP:', find_TP(df.actual_label.values, df.predicted_RF.values))
print('FN:', find_FN(df.actual_label.values, df.predicted_RF.values))
print('FP:', find_FP(df.actual_label.values, df.predicted_RF.values))
print('TN:', find_TN(df.actual_label.values, df.predicted_RF.values))


def find_conf_matrix_values(y_true, y_pred):
    # calculate TP, FN, FP, TN
    TP = find_TP(y_true, y_pred)
    FN = find_FN(y_true, y_pred)
    FP = find_FP(y_true, y_pred)
    TN = find_TN(y_true, y_pred)
    return TP, FN, FP, TN


def kobzar_confusion_matrix(y_true, y_pred):
    TP, FN, FP, TN = find_conf_matrix_values(y_true, y_pred)
    return np.array([[TN, FP], [FN, TP]])


print('\nkobzar_confusion_matrix, RF:')
print(kobzar_confusion_matrix(df.actual_label.values, df.predicted_RF.values))

assert np.array_equal(kobzar_confusion_matrix(df.actual_label.values, df.predicted_RF.values),
                      confusion_matrix(df.actual_label.values, df.predicted_RF.values)), \
    'kobzar_confusion_matrix() is not correct for RF'
assert np.array_equal(kobzar_confusion_matrix(df.actual_label.values, df.predicted_LR.values),
                      confusion_matrix(df.actual_label.values, df.predicted_LR.values)), \
    'kobzar_confusion_matrix() is not correct for LR'

# ---------------------------------------------------------------
# accuracy_score
# ---------------------------------------------------------------
print('\naccuracy_score (sklearn), RF:',
      accuracy_score(df.actual_label.values, df.predicted_RF.values))


def kobzar_accuracy_score(y_true, y_pred):
    # calculates the fraction of samples predicted correctly
    TP, FN, FP, TN = find_conf_matrix_values(y_true, y_pred)
    return (TP + TN) / (TP + FN + FP + TN)


assert kobzar_accuracy_score(df.actual_label.values, df.predicted_RF.values) == \
    accuracy_score(df.actual_label.values, df.predicted_RF.values), 'kobzar_accuracy_score failed on RF'
assert kobzar_accuracy_score(df.actual_label.values, df.predicted_LR.values) == \
    accuracy_score(df.actual_label.values, df.predicted_LR.values), 'kobzar_accuracy_score failed on LR'

print('Accuracy RF: %.3f' % (kobzar_accuracy_score(df.actual_label.values, df.predicted_RF.values)))
print('Accuracy LR: %.3f' % (kobzar_accuracy_score(df.actual_label.values, df.predicted_LR.values)))

# ---------------------------------------------------------------
# recall_score
# ---------------------------------------------------------------
print('\nrecall_score (sklearn), RF:',
      recall_score(df.actual_label.values, df.predicted_RF.values))


def kobzar_recall_score(y_true, y_pred):
    # calculates the fraction of positive samples predicted correctly
    TP, FN, FP, TN = find_conf_matrix_values(y_true, y_pred)
    return TP / (TP + FN)


assert kobzar_recall_score(df.actual_label.values, df.predicted_RF.values) == \
    recall_score(df.actual_label.values, df.predicted_RF.values), 'kobzar_recall_score failed on RF'
assert kobzar_recall_score(df.actual_label.values, df.predicted_LR.values) == \
    recall_score(df.actual_label.values, df.predicted_LR.values), 'kobzar_recall_score failed on LR'

print('Recall RF: %.3f' % (kobzar_recall_score(df.actual_label.values, df.predicted_RF.values)))
print('Recall LR: %.3f' % (kobzar_recall_score(df.actual_label.values, df.predicted_LR.values)))

# ---------------------------------------------------------------
# precision_score
# ---------------------------------------------------------------
print('\nprecision_score (sklearn), RF:',
      precision_score(df.actual_label.values, df.predicted_RF.values))


def kobzar_precision_score(y_true, y_pred):
    # calculates the fraction of predicted positives samples that are actually positive
    TP, FN, FP, TN = find_conf_matrix_values(y_true, y_pred)
    return TP / (TP + FP)


assert kobzar_precision_score(df.actual_label.values, df.predicted_RF.values) == \
    precision_score(df.actual_label.values, df.predicted_RF.values), 'kobzar_precision_score failed on RF'
assert kobzar_precision_score(df.actual_label.values, df.predicted_LR.values) == \
    precision_score(df.actual_label.values, df.predicted_LR.values), 'kobzar_precision_score failed on LR'

print('Precision RF: %.3f' % (kobzar_precision_score(df.actual_label.values, df.predicted_RF.values)))
print('Precision LR: %.3f' % (kobzar_precision_score(df.actual_label.values, df.predicted_LR.values)))

# ---------------------------------------------------------------
# f1_score
# ---------------------------------------------------------------
print('\nf1_score (sklearn), RF:',
      f1_score(df.actual_label.values, df.predicted_RF.values))


def kobzar_f1_score(y_true, y_pred):
    # calculates the F1 score
    recall = kobzar_recall_score(y_true, y_pred)
    precision = kobzar_precision_score(y_true, y_pred)
    return 2 * (precision * recall) / (precision + recall)


# Порівнюємо з точністю до похибки обчислень з плаваючою комою:
# sklearn рахує F1 за еквівалентною формулою 2TP/(2TP+FP+FN),
# тому результати можуть відрізнятися в останньому знаку (~1e-16).
assert np.isclose(kobzar_f1_score(df.actual_label.values, df.predicted_RF.values),
                  f1_score(df.actual_label.values, df.predicted_RF.values)), 'kobzar_f1_score failed on RF'
assert np.isclose(kobzar_f1_score(df.actual_label.values, df.predicted_LR.values),
                  f1_score(df.actual_label.values, df.predicted_LR.values)), 'kobzar_f1_score failed on LR'

print('F1 RF: %.3f' % (kobzar_f1_score(df.actual_label.values, df.predicted_RF.values)))
print('F1 LR: %.3f' % (kobzar_f1_score(df.actual_label.values, df.predicted_LR.values)))

# ---------------------------------------------------------------
# Порівняння результатів для різних порогів
# ---------------------------------------------------------------
print('\nscores with threshold = 0.5')
print('Accuracy RF: %.3f' % (kobzar_accuracy_score(df.actual_label.values, df.predicted_RF.values)))
print('Recall RF: %.3f' % (kobzar_recall_score(df.actual_label.values, df.predicted_RF.values)))
print('Precision RF: %.3f' % (kobzar_precision_score(df.actual_label.values, df.predicted_RF.values)))
print('F1 RF: %.3f' % (kobzar_f1_score(df.actual_label.values, df.predicted_RF.values)))
print('')
print('scores with threshold = 0.25')
print('Accuracy RF: %.3f' % (kobzar_accuracy_score(df.actual_label.values,
                                                    (df.model_RF >= 0.25).astype('int').values)))
print('Recall RF: %.3f' % (kobzar_recall_score(df.actual_label.values,
                                                (df.model_RF >= 0.25).astype('int').values)))
print('Precision RF: %.3f' % (kobzar_precision_score(df.actual_label.values,
                                                      (df.model_RF >= 0.25).astype('int').values)))
print('F1 RF: %.3f' % (kobzar_f1_score(df.actual_label.values,
                                        (df.model_RF >= 0.25).astype('int').values)))

# ---------------------------------------------------------------
# roc_curve та roc_auc_score
# ---------------------------------------------------------------
fpr_RF, tpr_RF, thresholds_RF = roc_curve(df.actual_label.values, df.model_RF.values)
fpr_LR, tpr_LR, thresholds_LR = roc_curve(df.actual_label.values, df.model_LR.values)

plt.figure()
plt.plot(fpr_RF, tpr_RF, 'r-', label='RF')
plt.plot(fpr_LR, tpr_LR, 'b-', label='LR')
plt.plot([0, 1], [0, 1], 'k-', label='random')
plt.plot([0, 0, 1, 1], [0, 1, 1, 1], 'g-', label='perfect')
plt.legend()
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.show()

auc_RF = roc_auc_score(df.actual_label.values, df.model_RF.values)
auc_LR = roc_auc_score(df.actual_label.values, df.model_LR.values)
print('\nAUC RF:%.3f' % auc_RF)
print('AUC LR:%.3f' % auc_LR)

plt.figure()
plt.plot(fpr_RF, tpr_RF, 'r-', label='RF AUC: %.3f' % auc_RF)
plt.plot(fpr_LR, tpr_LR, 'b-', label='LR AUC: %.3f' % auc_LR)
plt.plot([0, 1], [0, 1], 'k-', label='random')
plt.plot([0, 0, 1, 1], [0, 1, 1, 1], 'g-', label='perfect')
plt.legend()
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.show()
