# #1 Pisanie funkcji z argumentami, w tym z domyślnymi.


def powitanie(imie='Anonim'):
    print(f'Witaj, {imie}!')

powitanie()
powitanie('Jan')


# #2 Funkcja input


imie = input('Podaj swoje imię:')
print(f'Cześć, {imie}!')


# #3 Rzucanie własnego wyjątku z komunikatem, np. raise Exception('Podano nieporawne dane')



def dzielenie(a, b):
    if b == 0:
        raise Exception('Nie można dzielić przez zero!')
    return a/b


# #4. funkcja sufit -> math.ceil, do zaokrąglania wartości całkowitych w górę


import math

x = 4.2
zaokraglone = math.ceil(x)
print (zaokraglone)


#5 tworzenie krotek


krotka = (1,2,3)
krotka2 = tuple([4,4,4,5,6])

print(krotka)
print(krotka2)


# # #6  podział listy na 2 niezależne listy, np. [-2, 2, -3, 4] można podzielić na listę
# # liczb dodatnich [2, 4] i ujemnych [-2, -3]; najprościej to osiągnąć tworząc 2 puste listy
# # i potem przeglądając wyjściową listę odpowiednio dodawać element do jednej z nich
# # na podstawie warunku w if 

lista = [-2,2,-3,-3,-3,4,5,5,5,6,6,6]
dodatnie = []
ujemne = []

for element in lista:
    if element > 0:
        dodatnie.append(element)
    else:
        ujemne.append(element)

print(dodatnie)
print(ujemne)

# # 7. znajomość podstawowoych operatorów typu =. ==, !=, is, is not, is in, +, +=, -, ...

#Operator = służy do przypisania wartości do zmiennej, == porównuje wartości, 
# != oznacza nierówność, is i is not porównują tożsamość obiektów, in sprawdza 
# czy element jest w sekwencji, a + dodaje elementy (łączenie łańcuchów, list itp.), 
# - wykonuje odejmowanie itp.

# # 8. znajmość pętli w Python (zarówno while, jak i for); może być przydatne stosowanie
# enumerate https://realpython.com/python-enumerate/

i = 0
while i < 5:
    print(i)
    i +=1

lista = [1, 2 , 3]
for element in lista:
    print(element)

lista = ['a', 'b', 'c']
for indeks, wartosc in enumerate(lista):
    print(f'Indeks: {indeks}, Wartość: {wartosc}')

# # 9. importowanie modułu, importowanie modułu z aliasem, importowanie konkretnej funkcji z modułu
# np. import numpy
# import numpy as np
# from numpy import array

# # 10. uruchamianie modułu jako skryptu: if __name__ == '__main__':
# więcej: https://realpython.com/if-name-main-python/

def funkcja():
    print('Wywołanie funkcji')

if __name__ == '__main__':
    print('Uruchomiono jako skrypt')
    funkcja()

# # 11. odczyt z pliku tekstowego

with open('nazwa_pliku.txt', 'r') as plik:
    dane = plik.read()
    print(dane)

# #12. operacje na łańcuchach znaków: metody replace, lower, upper, split ->
# podział łańcucha znaków na słowa względem danego separatora.

tekst = 'To jest przykładowy tekst.'
nowy_tekst = tekst.replace('jest', 'był')
male_litery = tekst.lower()
duze_litery = tekst.upper()
slowa = tekst.split(' ')

# #13. zliczanie słów za pomocą słownika, tj. kluczem jest słowo, a wartością liczba jego wystąpień
# w tekście 

tekst = 'To jest przykładowy tekst. Jest to tekst do zliczenia słów.'
slownik = {}

for slowo in tekst.split(' '):
    if slowo in slownik:
        slownik[slowo] += 1
    else:
        slownik[slowo] = 1

print(slownik)

# #14. pisanie własnego generatora, yield

def generator():
    yield 1
    yield 2
    yield 3

for liczba in generator():
    print(liczba)

# #15. pisanie własnego iteratora

class Licznik:
    def __init__(self, limit):
        self.limit = limit
        self.licznik = 0

    def __iter__(self):
        return self

    def __next__(self):
        if self.licznik < self.limit:
            self.licznik += 1
            return self.licznik
        else:
            raise StopIteration

for liczba in Licznik(3):
    print(liczba)

# #16. pisanie własnej klasy, metoda __init__, pisanie metod w klasie, 
# metody __str__ i __eq__, odwołanie do klasy rodzicielskiej za pomocą
# funkcji super() -> https://docs.python.org/3/library/functions.html#super,
# https://www.tutorialsteacher.com/python/super-method  


class Osoba:
    def __init__(self, imie, nazwisko):
        self.imie = imie
        self.nazwisko = nazwisko

    def przedstaw_sie(self):
        return f'Jestem {self.imie} {self.nazwisko}'

class Student(Osoba):
    def __init__(self, imie, nazwisko, numer_indeksu):
        super().__init__(imie, nazwisko)
        self.numer_indeksu = numer_indeksu

    def przedstaw_sie(self):
        return f'Jestem {self.imie} {self.nazwisko} (indeks: {self.numer_indeksu})'

    def __str__(self):
        return self.przedstaw_sie()

student = Student('Jan', 'Kowalski', '12345')
print(student)  # Wyświetli "Jestem Jan Kowalski (indeks: 12345)"
