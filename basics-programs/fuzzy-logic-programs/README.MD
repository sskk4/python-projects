Zbiór skryptów demonstracyjnych dla systemów wnioskowania rozmytego do obliczania napiwków w restauracji na podstawie jakości jedzenia i obsługi.
Pliki
1. membership.py
Podstawowa implementacja funkcji przynależności rozmytej:

Funkcja trójkątna (triangular) - parametry: a, b, c
Funkcja trapezowa (trapezoidal) - parametry: a, b, c, d
Wizualizacja obu typów funkcji na wykresach
Dobre do zrozumienia podstaw logiki rozmytej

2. food-quality.py
Klasyczny sterownik rozmyty Mamdaniego (biblioteka scikit-fuzzy):

Wejścia: jakość obsługi (0-10), jakość jedzenia (0-10)
Wyjście: napiwek (0-20%)
Funkcje przynależności: trapezowe i trójkątne (BAD, MEDIUM, HIGH)
9 reguł pokrywających wszystkie kombinacje wejść
Pełna wizualizacja: wejścia, wyjścia, proces fuzzyfikacji/defuzzyfikacji
Przykład: service=10, food=0 → oblicza napiwek

3. tipper_iv_1.py
Zaawansowany sterownik z przedziałowo-rozmytymi zbiorami typu 2 (IT2FS) (biblioteka pyit2fls):

Wejścia: food (0-10), service (0-10)
Wyjście: tip (0-20%)
Zbiory IT2FS z górną i dolną funkcją przynależności (dodatkowa niepewność)
9 reguł Mamdaniego z defuzzyfikacją metodą Centroid (algorytm KM)
Generuje wykresy:

Wpływ pojedynczych zmiennych (przy drugiej=const)
Wykres 3D zależności (food, service, tip)


Eksport do CSV (tipper_iv.csv) dla analizy numerycznej

4. tipper_tsk.py
Sterownik Takagi-Sugeno-Kang (TSK) - typ 1 (biblioteka pyit2fls):

Wejścia: food, service (0-10)
Wyjście: tip (funkcja liniowa, nie zbiór rozmyty!)
Zbiory T1FS: low, medium, high (trapezowe i trójkątne)
Funkcje wyjściowe:

low_tip(x1,x2) = 0.5*x1 + 0.5*x2
medium_tip(x1,x2) = 0.7*x1 + 0.7*x2
high_tip(x1,x2) = x1 + x2


9 reguł TSK - następniki to funkcje, nie zbiory rozmyte
Przykład: food=6.5, service=5.0 → zwraca wartość numeryczną

Kiedy użyć którego?

membership.py - nauka podstaw, testowanie funkcji przynależności
food-quality.py - prosty sterownik Mamdani, łatwy w implementacji
tipper_iv_1.py - gdy potrzebna obsługa niepewności (IT2FS), analiza 3D, eksport danych
tipper_tsk.py - gdy wyjście ma być funkcją liniową parametrów (efektywniejsze obliczeniowo)

Zależności
bashpip install numpy scikit-fuzzy matplotlib pyit2fls pandas
Uwaga: Pliki używają różnych bibliotek - scikit-fuzzy vs pyit2fls - nie są wzajemnie kompatybilne!