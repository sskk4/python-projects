from statistics import stdev
import numpy as np
from matplotlib.colors import ListedColormap
from sklearn.metrics import confusion_matrix, accuracy_score, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
import matplotlib.pyplot as plt



# atrybuty warunkowe
# odpowiednio wzrost w cm
# waga w kg
# na podstawie tych atrybutów będziemy
# przewidywać atrybut decyzyjny
X = np.array([[152, 45],
              [152, 55],
              [152, 65],
              [152, 75],
              [152, 90],
              [170, 45],
              [170, 55],
              [170, 65],
              [170, 75],
              [170, 90],
              [190, 45],
              [190, 55],
              [190, 65],
              [190, 75],
              [190, 90],
              [190, 120]
              ])

# wartości atrybutu decyzyjnego
# BMI (body mass index)
# 0 - nieprawidłowe BMI
# 1 - prawidłowe BMI
y = np.array([1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 1, 0])

# konwencja w scikit-learn to zawsze nazywać atrybuty
# warunkowe X, a atrybut decyzyjny y

# wymiary numpy arrays
# wymiary atrybutów warunkowych
# tutaj (16,2), czyli 16 wierszy po 2 kolumny
print(X.shape)
# wymiary atrybutu decyzyjnego
# tutaj 16 wierszy, jest to wektor, nieposiadający kolumn
print(y.shape)
# zawsze musi być zgodność wymiarów pomiędzy X a y

# podział danych na treningowe i testowe
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15)

# klasyczny (ostry) knn
# ustalamy liczbę sąsiadów na 3
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)

# wyznaczamy decyzje dla danych testowych
y_predicted = knn.predict(X_test)
print('classifier assigned labels', y_predicted)

# możemy dla tak małego zbioru przekonać się
# czy są one takie same, jak prawidłowe decyzje dla
# tych obiektów
print('real labels', y_test)

# liczymy wartość accuracy dla danych testowych
# każdy klasyfikator w scikit-learn domyślnie zwraca
# jako score (miara jakości) accuracy
print('knn accuracy = ', knn.score(X_test, y_test))
# zatem powinno to być równoważne temu
print('knn accuracy', accuracy_score(y_test, y_predicted))

# można też obliczyć macierz pomyłek
print(confusion_matrix(y_test, knn.predict(X_test)))
# i ją zwizualizować
disp = ConfusionMatrixDisplay(confusion_matrix=confusion_matrix(y_test, y_predicted), display_labels=knn.classes_)
disp.plot()
plt.show()

skf = StratifiedKFold(n_splits=5, random_state=5, shuffle=True)
# można wykonać kroswalidację, aby przekonać się
# o stabilności modelu, domyślnie obliczane jest accuracy
acc_cross_val = cross_val_score(cv=skf, estimator=knn, X=X, y=y)
# można zmienić miarę jakości na inną, tutaj roc auc
roc_auc_cross_val = cross_val_score(cv=skf, estimator=knn, X=X, y=y, scoring='roc_auc')
# CROSS-VALIDACJA WYKONUJE PODZIAŁ NA DANE TRENINGOWE I TESTOWE
# NIEZALEŻNIE OD POPRZEDNIO ZDEFINIOWANEGO PROSTEGO PODZIAŁU
print('accuracy z crossvalidacji ', acc_cross_val)
print('roc auc z crossvalidacji', roc_auc_cross_val)

print('średnia wartość i odchylenie standardowe acc', np.mean(acc_cross_val), '+-', stdev(acc_cross_val))
print('średnia wartość i odchylenie standardowe auc roc', np.mean(roc_auc_cross_val), '+-', stdev(roc_auc_cross_val))

# wizualizacja danych w przestrzeni dwuwymiarowej
# widać, że granica decyzji jest nieliniowa
mycmap = ListedColormap([[0.267004, 0.004874, 0.329415, 1.0],
                         [0.993248, 0.906157, 0.143936, 1.0]])

plt.scatter(X[:, 0], X[:, 1], c=y, cmap=mycmap)
plt.xlabel('wzrost [cm]')
plt.ylabel('waga [kg]')
plt.colorbar(label='bmi ok')
plt.clim(0, 1)
plt.show()


