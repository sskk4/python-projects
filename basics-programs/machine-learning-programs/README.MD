1. bmi_mode_data.py
Podstawowa klasyfikacja KNN na ręcznie stworzonych danych BMI:

Dane: 16 obiektów (wzrost, waga) → klasyfikacja BMI (0=nieprawidłowe, 1=prawidłowe)
Klasyfikator: standardowy KNN (k=3)
Ewaluacja:

Podział train/test (85%/15%)
Macierz pomyłek (confusion matrix)
Cross-walidacja (5-fold, stratified)
Metryki: accuracy, ROC AUC (± odchylenie standardowe)


Wizualizacja: scatter plot z granicą decyzji (przestrzeń 2D: wzrost vs waga)
Prosty przykład do nauki podstaw klasyfikacji

2. bmi.py
Rozszerzony KNN na większym zbiorze danych BMI z pliku CSV:

Dane: bmi.csv (wzrost, waga) → BMI OK/nieOK
Funkcje:

Wczytywanie danych z pandas DataFrame
Podział train/test (70%/30%)
Obliczanie TPR, FPR z macierzy pomyłek
Cross-walidacja (accuracy i ROC AUC)


Porównanie metod nienadzorownych:

DBSCAN (min_samples=10, eps=12)
K-Means (3 klastry)
KNN (klasyfikacja nadzorowana)


Pokazuje, że klasteryzacja ≠ klasyfikacja

Wymagany plik: bmi.csv (kolumny: wzrost, waga, bmi_ok)
3. bmi_fuzzy_knn.py
Porównanie Fuzzy KNN vs klasyczny KNN na danych BMI:

Algorytmy:

KNeighborsClassifier (scikit-learn, k=3)
FuzzyKNN (biblioteka FuzzyKNN, k=3)


Funkcjonalność:

predict() - ostre etykiety (0 lub 1)
predict_proba() - stopnie przynależności rozmytej do każdej klasy


Wizualizacje (6 subplots):

Prawdziwe etykiety
KNN (ostry)
Fuzzy KNN (zbinaryzowany)
Fuzzy KNN - przynależność do klasy 0
Fuzzy KNN - przynależność do klasy 1
(puste)


Ewaluacja: macierze pomyłek, cross-walidacja (ROC AUC ± std)
Pokazuje rozmytą niepewność klasyfikacji

Wymagania:

bmi.csv
Biblioteka FuzzyKNN (GitHub: FuzzyKNN/fknn.py)

4. iris_multiclass_example.py
Fuzzy KNN na wieloklasowym zbiorze Iris (3 gatunki kwiatów):

Dane: load_iris() - 4 atrybuty (długość/szerokość płatków/działek)
Algorytmy: KNN vs Fuzzy KNN (k=3)
Wizualizacje:

2D: scatter plots (pierwsze 2 atrybuty)
3D: pierwszych 3 atrybutów z przynależnością rozmytą
6 subplots:

Real labels
KNN (ostry)
Fuzzy KNN (zbinaryzowany)
4-6. Fuzzy KNN - przynależność do klas 0, 1, 2 (osobno dla każdego gatunku)




Metryka: ROC AUC OvO (One-vs-One) dla multi-class
Pokazuje, jak Fuzzy KNN radzi sobie z problemem wieloklasowym

5. fcm_iris.py
Fuzzy C-Means (FCM) - rozmyta klasteryzacja na Iris:

Algorytm: fuzz.cluster.cmeans() (scikit-fuzzy)

c=3 (liczba klastrów)
m=2 (parametr rozmycia)
error=0.001, maxiter=10000


Zwraca:

cntr - środki klastrów
u - macierz przynależności rozmytej (U matrix)
jm - historia funkcji celu
fpc - Fuzzy Partition Coefficient (miara jakości)


Porównanie z K-Means (ostry):

Wizualizacja środków klastrów (czerwony 'x')
FCM pokazuje stopnie przynależności obiektu do każdego klastra


Wizualizacje:

2D: 10 obiektów z każdej klasy (total 30)
2D: wszystkie 150 obiektów
3D: przynależność do każdego klastra (osobne wykresy)


FCM lepsze dla nakładających się klastrów

Kiedy użyć którego?
Klasyfikacja (nadzorowana):

bmi_mode_data.py - nauka podstaw KNN, mały dataset
bmi.py - klasyczny KNN + porównanie z klasteryzacją
bmi_fuzzy_knn.py - gdy potrzebna niepewność klasyfikacji (np. decyzje medyczne)
iris_multiclass_example.py - problemy wieloklasowe z Fuzzy KNN

Klasteryzacja (nienadzorowana):

fcm_iris.py - gdy chcesz rozmytych przynależności do klastrów (obiekty mogą należeć do wielu grup jednocześnie)
FCM vs K-Means: FCM lepsze gdy granice klastrów są nieostre
