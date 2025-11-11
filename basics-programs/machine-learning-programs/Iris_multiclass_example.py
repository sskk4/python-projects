from statistics import stdev
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.datasets import load_iris
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
import numpy as np
from FuzzyKNN.fknn import FuzzyKNN
from mpl_toolkits.mplot3d import Axes3D

X, y = load_iris(return_X_y=True)
# dodatkowo ładujemy nazwy atrybutów warunkowych
attributes_names = load_iris().feature_names
decision_names = load_iris().target_names

# podział danych na treningowe i testowe
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)

# klasyczny (ostry) knn
# ustalamy liczbę sąsiadów na 3
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)

# rozmyty knn
fknn = FuzzyKNN(k=3)
fknn.fit(X_train, y_train)

print('knn assigned labels ', knn.predict(X_test))
print('fuzzy knn assigned labels ', fknn.predict(X_test))
print('real labels ', y_test)

print('knn accuracy ', knn.score(X_test, y_test))
print('fuzzy knn accuracy ', fknn.score(X_test, y_test))

# macierz pomyłek dla crisp knn
disp = ConfusionMatrixDisplay(confusion_matrix=confusion_matrix(y_test, knn.predict(X_test)), display_labels=knn.classes_)
disp.plot()
plt.show()

# macierz pomyłek dla fuzzy knn
disp = ConfusionMatrixDisplay(confusion_matrix=confusion_matrix(y_test, fknn.predict(X_test)), display_labels=fknn.classes)
disp.plot()
plt.show()

knn_roc_auc_cross_val = cross_val_score(cv=5, estimator=knn, X=X, y=y, scoring='roc_auc_ovo')
fknn_roc_auc_cross_val = cross_val_score(cv=5, estimator=fknn, X=X, y=y, scoring='roc_auc_ovo')

print(knn_roc_auc_cross_val)
print('średnie roc auc dla knna ', np.mean(knn_roc_auc_cross_val), '+-', stdev(knn_roc_auc_cross_val))

print(fknn_roc_auc_cross_val)
print('średnie roc auc dla fuzzy knna ', np.mean(fknn_roc_auc_cross_val), '+-', stdev(fknn_roc_auc_cross_val))

mycmap = ListedColormap([[0.267004, 0.004874, 0.329415, 1.0],
                         [0.128729, 0.563265, 0.551229],
                         [0.993248, 0.906157, 0.143936, 1.0]])

plt.subplot(231)
plt.scatter(X_test[:, 0], X_test[:, 1], c=y_test, cmap=mycmap)
plt.xlabel(attributes_names[0])
plt.ylabel(attributes_names[1])
plt.colorbar(label='gatunek')
plt.title('real labels')
plt.clim(0, 2)

plt.subplot(232)
plt.scatter(X_test[:, 0], X_test[:, 1], c=knn.predict(X_test), cmap=mycmap)
plt.xlabel(attributes_names[0])
plt.ylabel(attributes_names[1])
plt.colorbar(label='gatunek')
plt.title('crisp knn')
plt.clim(0, 2)

plt.subplot(233)
plt.scatter(X_test[:, 0], X_test[:, 1], c=fknn.predict(X_test), cmap=mycmap)
plt.xlabel(attributes_names[0])
plt.ylabel(attributes_names[1])
plt.colorbar(label='gatunek')
plt.title('zbinaryzowany fuzzy knn')
plt.clim(0, 2)

plt.subplot(234)
plt.scatter(X_test[:, 0], X_test[:, 1], c=fknn.predict_proba(X_test)[:, 0])
plt.xlabel(attributes_names[0])
plt.ylabel(attributes_names[1])
plt.colorbar(label='gatunek')
plt.title('fuzzy knn - przynależność do klasy 0 ' + decision_names[0])
plt.clim(0, 1)

plt.subplot(235)
plt.scatter(X_test[:, 0], X_test[:, 1], c=fknn.predict_proba(X_test)[:, 1])
plt.xlabel(attributes_names[0])
plt.ylabel(attributes_names[1])
plt.colorbar(label='gatunek')
plt.title('fuzzy knn - przynależność do klasy 1 ' + decision_names[1])
plt.clim(0, 1)

plt.subplot(236)
plt.scatter(X_test[:, 0], X_test[:, 1], c=fknn.predict_proba(X_test)[:, 2])
plt.xlabel(attributes_names[0])
plt.ylabel(attributes_names[1])
plt.colorbar(label='gatunek')
plt.title('fuzzy knn - przynależność do klasy 2 ' + decision_names[2])
plt.clim(0, 1)
plt.show()


fig = plt.figure()
ax = fig.add_subplot(projection='3d')

ax.scatter(X_test[:, 0], X_test[:, 1], X_test[:, 2], c=fknn.predict(X_test), cmap=mycmap)

ax.set_xlabel(attributes_names[0])
ax.set_ylabel(attributes_names[1])
ax.set_zlabel(attributes_names[2])
plt.title('zbinaryzowany fuzzy knn')

plt.show()

