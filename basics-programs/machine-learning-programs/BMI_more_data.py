from statistics import stdev
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
import numpy as np

# wczytujemy dane z formatu csv (comma seperated values)
data = pd.read_csv('bmi.csv')

# poglądowo jak działa pandas data frame
# dużo więcej możliwości niż tablica w numpy
print(data)

# tutaj musimy "ręcznie" podzielić sobie atrybuty
# na warunkowe i decyzyjny

X = data.iloc[:, :-1].to_numpy()
y = data.iloc[:, -1].to_numpy()

# podział danych na treningowe i testowe
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)

# klasyczny (ostry) knn
# ustalamy liczbę sąsiadów na 3
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)

# wyznaczamy decyzje dla danych testowych
y_predicted = knn.predict(X_test)

# można także uzyskać wartości tp, tn, fp, fn
# z macierzy pomyłek
tn, fp, fn, tp = confusion_matrix(y_test, knn.predict(X_test)).ravel()
# obliczmy true positive rate (tpr)
print('tpr', tp / (tp + fn))
# obliczmy false positive rate (fpr)
print('fpr', fp / (fp + tn))

# i zwizualizować macierz pomyłek
disp = ConfusionMatrixDisplay(confusion_matrix=confusion_matrix(y_test, y_predicted), display_labels=knn.classes_)
disp.plot(cmap='Blues')
plt.show()

# można wykonać kroswalidację, aby przekonać się
# o stabilności modelu, domyślnie obliczane jest accuracy
acc_cross_val = cross_val_score(cv=5, estimator=knn, X=X, y=y)
# można zmienić miarę jakości na inną, tutaj roc auc
# CROSS-VALIDACJA WYKONUJE PODZIAŁ NA DANE TRENINGOWE I TESTOWE
# NIEZALEŻNIE OD POPRZEDNIO ZDEFINIOWANEGO PROSTEGO PODZIAŁU
roc_auc_cross_val = cross_val_score(cv=5, estimator=knn, X=X, y=y, scoring='roc_auc')
print('accuracy z crossvalidacji ', acc_cross_val)
print('roc auc z crossvalidacji', roc_auc_cross_val)

print('średnia wartość i odchylenie standardowe acc', np.mean(acc_cross_val), '+-', stdev(acc_cross_val))
print('średnia wartość i odchylenie standardowe auc roc', np.mean(roc_auc_cross_val), '+-', stdev(roc_auc_cross_val))

# zestawienie wizualne danych testowych i poprawnych decyzji
# z decyzjami przypisanymi przez klasyfikator
# ważna uwaga - tylko dlatego, że dane są jedynie dwuwymiarowe
# to możliwa jest taka wizualizacja, zwykle nie jest to niestety
# możliwe, jednak tutaj ma to wartość "pokazową"

mycmap = ListedColormap([[0.267004, 0.004874, 0.329415, 1.0],
                         [0.993248, 0.906157, 0.143936, 1.0]])

plt.subplot(121)
plt.scatter(X_test[:, 0], X_test[:, 1], c=y_test, cmap=mycmap)
plt.xlabel('wzrost [cm]')
plt.ylabel('waga [kg]')
plt.colorbar(label='bmi ok')
plt.title('real labels')
plt.clim(0, 1)

plt.subplot(122)
plt.scatter(X_test[:, 0], X_test[:, 1], c=y_predicted, cmap=mycmap)
plt.xlabel('wzrost [cm]')
plt.ylabel('waga [kg]')
plt.colorbar(label='bmi ok')
plt.title('classifier assigned labels')
plt.clim(0, 1)

plt.show()


# tutaj na marginesie
# pokazano że różne metody
# klasteryzacji niekoniecznie
# odnajdują klastry zbieżne z
# wartościami decyzji
plt.subplot(221)
plt.scatter(X[:, 0], X[:, 1], c=y)
plt.title("Real labels")

plt.subplot(222)
plt.scatter(X[:, 0], X[:, 1], c=DBSCAN(min_samples=10, eps=12).fit_predict(X))
plt.title("DBSCAN assigned labels")

plt.subplot(223)
plt.scatter(X[:, 0], X[:, 1], c=KMeans(n_clusters=3).fit_predict(X))
plt.title("K-Means assigned labels")

plt.subplot(224)
plt.scatter(X_test[:, 0], X_test[:, 1], c=knn.predict(X_test))
plt.title("k-NN Assigned labels")

plt.show()