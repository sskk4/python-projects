import numpy as np
import matplotlib.pyplot as plt


# Funkcja przynależności trójkątna
def triangular_membership(x, a, b, c):
    if x < a or x > c:
        return 0
    elif a <= x < b:
        return (x - a) / (b - a)
    elif b <= x <= c:
        return (c - x) / (c - b)


# Funkcja przynależności trapezowa
def trapezoidal_membership(x, a, b, c, d):
    if x < a or x > d:
        return 0
    elif a <= x < b:
        return (x - a) / (b - a)
    elif b <= x <= c:
        return 1
    elif c < x <= d:
        return (d - x) / (d - c)


# Testowanie funkcji dla różnych wartości
x_values = np.linspace(0, 10, 100)
triangle_values = [triangular_membership(x, 2, 5, 8) for x in x_values]
trapezoid_values = [trapezoidal_membership(x, 1, 3, 7, 9) for x in x_values]

# Wizualizacja funkcji przynależności
plt.figure(figsize=(12, 6))

# Wykres funkcji przynależności trójkątnej
plt.subplot(1, 2, 1)
plt.plot(x_values, triangle_values, label="Triangular (2, 5, 8)", color="blue")
plt.title("Funkcja przynależności trójkątna")
plt.xlabel("x")
plt.ylabel("Stopień przynależności")
plt.grid()
plt.legend()

# Wykres funkcji przynależności trapezowej
plt.subplot(1, 2, 2)
plt.plot(x_values, trapezoid_values, label="Trapezoidal (1, 3, 7, 9)", color="green")
plt.title("Funkcja przynależności trapezowa")
plt.xlabel("x")
plt.ylabel("Stopień przynależności")
plt.grid()
plt.legend()

plt.tight_layout()
plt.show()
