from statistics import stdev
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
import numpy as np

# tutaj jest założenie że projekt z Githuba
# wypakujemy jako podfoler projektu w Pycharm
from FuzzyKNN.fknn import FuzzyKNN

# wczytujemy dane z formatu csv (comma seperated values)

data = pd.read_csv('C:\\Users\\pracownik\\PycharmProjects\\FuzzySystems\\bmi.csv')

# poglądowo jak działa pandas data frame
# dużo więcej możliwości niż tablica w numpy
print(data)

# tutaj musimy "ręcznie" podzielić sobie atrybuty
# na warunkowe i decyzyjny

X = data.iloc[:, :-1].to_numpy()
y = data.iloc[:, -1].to_numpy()

# podział danych na treningowe i testowe
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=5)

# klasyczny (ostry) knn
# ustalamy liczbę sąsiadów na 3
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)

print('--------------------------------')
print(knn.predict(X_test))
print(np.argmax(knn.predict_proba(X_test), axis=1))
print(knn.predict_proba(X_test))
print('--------------------------------')

# rozmyty knn
fknn = FuzzyKNN(k=3)
fknn.fit(X_train, y_train)

print('knn assigned labels ', knn.predict(X_test))
print('fuzzy knn assigned labels ', fknn.predict(X_test))
print('argmax', np.argmax(fknn.predict_proba(X_test), axis=1))
print('real labels ', y_test)

print('knn accuracy ', knn.score(X_test, y_test))
print('fuzzy knn accuracy ', fknn.score(X_test, y_test))

print('predict proba', fknn.predict_proba(X_test))

# macierz pomyłek dla crisp knn
disp = ConfusionMatrixDisplay(confusion_matrix=confusion_matrix(y_test, knn.predict(X_test)), display_labels=knn.classes_)
disp.plot()
#plt.show()

# macierz pomyłek dla fuzzy knn
disp2 = ConfusionMatrixDisplay(confusion_matrix=confusion_matrix(y_test, fknn.predict(X_test)), display_labels=fknn.classes)
disp2.plot()
plt.show()

skf = StratifiedKFold(n_splits=5, random_state=5, shuffle=True)
knn_roc_auc_cross_val = cross_val_score(cv=skf, estimator=knn, X=X, y=y, scoring='roc_auc')
print(cross_validate(cv=skf, estimator=knn, X=X, y=y, scoring=['roc_auc', 'accuracy']))
fknn_roc_auc_cross_val = cross_val_score(cv=skf, estimator=fknn, X=X, y=y, scoring='roc_auc')
print(cross_validate(cv=skf, estimator=fknn, X=X, y=y, scoring=['roc_auc', 'accuracy']))
print(knn_roc_auc_cross_val)
print('średnie roc auc dla knna ', np.mean(knn_roc_auc_cross_val), '+-', stdev(knn_roc_auc_cross_val))

print(fknn_roc_auc_cross_val)
print('średnie roc auc dla fuzzy knna ', np.mean(fknn_roc_auc_cross_val), '+-', stdev(fknn_roc_auc_cross_val))

mycmap = ListedColormap([[0.267004, 0.004874, 0.329415, 1.0],
                         [0.993248, 0.906157, 0.143936, 1.0]])

plt.subplot(231)
plt.scatter(X_test[:, 0], X_test[:, 1], c=y_test, cmap=mycmap)
plt.xlabel('wzrost [cm]')
plt.ylabel('waga [kg]')
plt.colorbar(label='bmi ok')
plt.title('real labels')
plt.clim(0, 1)

plt.subplot(232)
plt.scatter(X_test[:, 0], X_test[:, 1], c=knn.predict(X_test), cmap=mycmap)
plt.xlabel('wzrost [cm]')
plt.ylabel('waga [kg]')
plt.colorbar(label='bmi ok')
plt.title('crisp knn')
plt.clim(0, 1)

plt.subplot(233)
plt.scatter(X_test[:, 0], X_test[:, 1], c=fknn.predict(X_test), cmap=mycmap)
plt.xlabel('wzrost [cm]')
plt.ylabel('waga [kg]')
plt.colorbar(label='bmi ok')
plt.title('zbinaryzowany fuzzy knn')
plt.clim(0, 1)

plt.subplot(234)
plt.scatter(X_test[:, 0], X_test[:, 1], c=fknn.predict_proba(X_test)[:, 0])
plt.xlabel('wzrost [cm]')
plt.ylabel('waga [kg]')
plt.colorbar(label='bmi ok')
plt.title('fuzzy knn - przynależność do klasy 0')
plt.clim(0, 1)

plt.subplot(235)
plt.scatter(X_test[:, 0], X_test[:, 1], c=fknn.predict_proba(X_test)[:, 1])
plt.xlabel('wzrost [cm]')
plt.ylabel('waga [kg]')
plt.colorbar(label='bmi ok')
plt.title('fuzzy knn - przynależność do klasy 1')
plt.clim(0, 1)
plt.show()


