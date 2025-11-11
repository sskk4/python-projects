import numpy as np
from matplotlib.colors import ListedColormap
from sklearn.cluster import KMeans
from sklearn.datasets import load_iris
import skfuzzy as fuzz
from matplotlib import pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# ładujemy zbiór uczący - irysy
X, y = load_iris(return_X_y=True)
# dodatkowo ładujemy nazwy atrybutów warunkowych
attributes_names = load_iris().feature_names
decision_names = load_iris().target_names

# wypisujemy na ekran
print(fuzz.cluster.cmeans(data=X.T, c=3, m=2, error=0.001, maxiter=10000))

# implementacja Fuzzy C-Means zwraca odpowiednio:
# środki klastrów, początkowy podział na klastry
# końcowy podział na klastry
# macierz odległości Euklidesa pomiędzy środkiem klastra a obiektami
# historię funkcji celu
# wykonaną liczbę iteracji
# obliczony FPC Fuzzy partition coefficient
cntr, u, u0, d, jm, p, fpc = fuzz.cluster.cmeans(data=X.T, c=3, m=2, error=0.001, maxiter=10000)

print('cluster centers')
print(cntr)

print('U matrix')
print(u.T)

print('objective function history')
print(jm)

print('Actual number of iterations')
print(p)

# FPC Fuzzy partition coefficient
print('FPC')
print(fpc)

mycmap = ListedColormap([[0.267004, 0.004874, 0.329415, 1.0],
                         [0.128729, 0.563265, 0.551229],
                         [0.993248, 0.906157, 0.143936, 1.0]])

plt.subplot(231)

# dla uproszczenia wizualizujemy po 10 obiektów
indexes = np.ravel(np.array([range(10), range(50,60), range(100,110)]))

#
plt.scatter(X[indexes, 0], X[indexes, 1], c=y[indexes], cmap=mycmap)
plt.xlabel(attributes_names[0])
plt.ylabel(attributes_names[1])
plt.colorbar(label='gatunek')
plt.title('real labels')
plt.clim(0, 2)

print(u.T[indexes])

# zamieniamy rozmytą przynależność do klastra na ostrą
y_crisp = np.argmax(u.T[indexes], axis=1)
print(y_crisp)

xx = np.concatenate((X[indexes, :], cntr), axis=0)
print('X')
print(X[indexes, :])
print('cntr')
print(cntr)
yy = np.concatenate((y_crisp, np.array([2, 2, 2])))

print(xx)

# porównawczo ostry algorytm k-means
kmeans = KMeans(n_clusters=3).fit(X[indexes])
# środki klastrów w tym algorytmie
kmeans_cluster_centers = kmeans.cluster_centers_

plt.subplot(232)
# wizualizujemy środek klastru za pomocą znaku x
plt.scatter(kmeans_cluster_centers[:, 0], kmeans_cluster_centers[:, 1], marker='x', color='red')
# kolorujemy obiekty wg ich przynależności do klastra
plt.scatter(X[indexes, 0], X[indexes, 1], c=kmeans.predict(X[indexes]), cmap=mycmap)
plt.xlabel(attributes_names[0])
plt.ylabel(attributes_names[1])
plt.colorbar(label='gatunek')
plt.title('k-means')
plt.clim(0, 2)


plt.subplot(233)
# wizualizujemy środek klastru za pomocą znaku x
plt.scatter(cntr[:, 0], cntr[:, 1], marker='x', color='red')
plt.scatter(X[indexes, 0], X[indexes, 1], c=y_crisp, cmap=mycmap)
plt.xlabel(attributes_names[0])
plt.ylabel(attributes_names[1])
plt.colorbar(label='gatunek')
plt.title('zbinaryzowany fuzzy cmeans')
plt.clim(0, 2)

plt.subplot(234)
plt.scatter(X[indexes, 0], X[indexes, 1], c=u.T[indexes, 0])
# wizualizujemy środek klastru za pomocą znaku x
plt.scatter(cntr[:, 0], cntr[:, 1], marker='x', color='red')
plt.xlabel(attributes_names[0])
plt.ylabel(attributes_names[1])
plt.colorbar(label='gatunek')
plt.title('fuzzy knn - przynależność do klasy 0')
plt.clim(0, 1)

plt.subplot(235)
plt.scatter(X[indexes, 0], X[indexes, 1], c=u.T[indexes, 1])
plt.scatter(cntr[:, 0], cntr[:, 1], marker='x', color='red')
plt.xlabel(attributes_names[0])
plt.ylabel(attributes_names[1])
plt.colorbar(label='gatunek')
plt.title('fuzzy knn - przynależność do klasy 1')
plt.clim(0, 1)

plt.subplot(236)
plt.scatter(X[indexes, 0], X[indexes, 1], c=u.T[indexes, 2])
plt.scatter(cntr[:, 0], cntr[:, 1], marker='x', color='red')
plt.xlabel(attributes_names[0])
plt.ylabel(attributes_names[1])
plt.colorbar(label='gatunek')
plt.title('fuzzy knn - przynależność do klasy 2')
plt.clim(0, 1)


plt.show()


plt.subplot(231)
plt.scatter(X[:, 0], X[:, 1], c=y, cmap=mycmap)
plt.scatter(cntr[:, 0], cntr[:, 1], marker='x', color='red')
plt.xlabel(attributes_names[0])
plt.ylabel(attributes_names[1])
plt.colorbar(label='gatunek')
plt.title('real labels')
plt.clim(0, 2)

kmeans = KMeans(n_clusters=3).fit(X)
kmeans_cluster_centers = kmeans.cluster_centers_

plt.subplot(232)
plt.scatter(X[:, 0], X[:, 1], c=kmeans.predict(X), cmap=mycmap)
plt.scatter(kmeans_cluster_centers[:, 0], kmeans_cluster_centers[:, 1], marker='x', color='red')
plt.xlabel(attributes_names[0])
plt.ylabel(attributes_names[1])
plt.colorbar(label='gatunek')
plt.title('real labels')
plt.clim(0, 2)

plt.subplot(233)
plt.scatter(X[:, 0], X[:, 1], c=np.argmax(u.T, axis=1), cmap=mycmap)
plt.scatter(cntr[:, 0], cntr[:, 1], marker='x', color='red')
plt.xlabel(attributes_names[0])
plt.ylabel(attributes_names[1])
plt.colorbar(label='gatunek')
plt.title('zbinaryzowany fuzzy cmeans')
plt.clim(0, 2)

plt.subplot(234)
plt.scatter(X[:, 0], X[:, 1], c=u.T[:, 0])
plt.scatter(cntr[:, 0], cntr[:, 1], marker='x', color='red')
plt.xlabel(attributes_names[0])
plt.ylabel(attributes_names[1])
plt.colorbar(label='gatunek')
plt.title('FCM - przynależność do klasy 0')
plt.clim(0, 1)

plt.subplot(235)
plt.scatter(X[:, 0], X[:, 1], c=u.T[:, 1])
plt.scatter(cntr[:, 0], cntr[:, 1], marker='x', color='red')
plt.xlabel(attributes_names[0])
plt.ylabel(attributes_names[1])
plt.colorbar(label='gatunek')
plt.title('FCM - przynależność do klasy 1')
plt.clim(0, 1)

plt.subplot(236)
plt.scatter(X[:, 0], X[:, 1], c=u.T[:, 2])
plt.scatter(cntr[:, 0], cntr[:, 1], marker='x', color='red')
plt.xlabel(attributes_names[0])
plt.ylabel(attributes_names[1])
plt.colorbar(label='gatunek')
plt.title('FCM - przynależność do klasy 2')
plt.clim(0, 1)

plt.show()

fig = plt.figure()
ax = fig.add_subplot(projection='3d')

ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=u.T[:, 0])
ax.scatter(cntr[:, 0], cntr[:, 1], cntr[:, 2], marker='x', color='red')

ax.set_xlabel(attributes_names[0])
ax.set_ylabel(attributes_names[1])
ax.set_zlabel(attributes_names[2])
plt.title('FCM - przynależność do klasy ' + decision_names[0])

fig = plt.figure()
ax = fig.add_subplot(projection='3d')

ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=u.T[:, 1])
ax.scatter(cntr[:, 0], cntr[:, 1], cntr[:, 2], marker='x', color='red')

ax.set_xlabel(attributes_names[0])
ax.set_ylabel(attributes_names[1])
ax.set_zlabel(attributes_names[2])
plt.title('FCM - przynależność do klasy ' + decision_names[1])

fig = plt.figure()
ax = fig.add_subplot(projection='3d')

ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=u.T[:, 2])
ax.scatter(cntr[:, 0], cntr[:, 1], cntr[:, 2], marker='x', color='red')

ax.set_xlabel(attributes_names[0])
ax.set_ylabel(attributes_names[1])
ax.set_zlabel(attributes_names[2])
plt.title('FCM - przynależność do klasy ' + decision_names[2])

plt.show()