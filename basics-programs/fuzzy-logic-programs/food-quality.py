import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import matplotlib.pyplot as plt

# zmienna wejściowa
quality_of_service = ctrl.Antecedent(np.arange(0, 10, 1), 'service_quality')
quality_of_food = ctrl.Antecedent(np.arange(0, 10, 1), 'food_quality')
# zmienna wyjściowa
tip = ctrl.Consequent(np.arange(0, 20, 1), 'tip')
# funkcje przynależności do zmiennej wejściowej
quality_of_service['BAD'] = fuzz.trapmf(quality_of_service.universe, [0, 0, 3, 5])
quality_of_service['MEDIUM'] = fuzz.trimf(quality_of_service.universe, [3, 5, 7])
quality_of_service['HIGH'] = fuzz.trapmf(quality_of_service.universe, [6, 7, 10, 10])
quality_of_service.view()

quality_of_food['BAD'] = fuzz.trapmf(quality_of_food.universe, [0, 0, 3, 5])
quality_of_food['MEDIUM'] = fuzz.trimf(quality_of_food.universe, [3, 5, 7])
quality_of_food['HIGH'] = fuzz.trapmf(quality_of_food.universe, [6, 7, 10, 10])
quality_of_food.view()
# funkcje przynależności do zmiennej wyjściowej
tip['POOR'] = fuzz.trapmf(tip.universe, [0, 0, 3, 5])
tip['AVERAGE'] = fuzz.trimf(tip.universe, [4, 8, 12])
tip['GENEROUS'] = fuzz.trapmf(tip.universe, [10, 15, 20, 20])
tip.view()
# reguły rozmyte
rule1 = ctrl.Rule(quality_of_service['BAD'] & quality_of_food['BAD'], tip['POOR'])
rule2 = ctrl.Rule(quality_of_service['BAD'] & quality_of_food['MEDIUM'], tip['AVERAGE'])
rule3 = ctrl.Rule(quality_of_service['BAD'] & quality_of_food['HIGH'], tip['GENEROUS'])
rule4 = ctrl.Rule(quality_of_service['MEDIUM'] & quality_of_food['BAD'], tip['POOR'])
rule5 = ctrl.Rule(quality_of_service['MEDIUM'] & quality_of_food['MEDIUM'], tip['AVERAGE'])
rule6 = ctrl.Rule(quality_of_service['MEDIUM'] & quality_of_food['HIGH'], tip['GENEROUS'])
rule7 = ctrl.Rule(quality_of_service['HIGH'] & quality_of_food['BAD'], tip['POOR'])
rule8 = ctrl.Rule(quality_of_service['HIGH'] & quality_of_food['MEDIUM'], tip['AVERAGE'])
rule9 = ctrl.Rule(quality_of_service['HIGH'] & quality_of_food['HIGH'], tip['GENEROUS'])
# definiujemy sterownik rozmyty
# sterownik składa z reguł rozmytych
# ale same reguły składają się ze zdefiniowanych wcześniej
# wejść/wyjść
tipper_ctrl = ctrl.ControlSystem([rule1, rule2, rule3, rule4, rule5, rule6, rule7, rule8, rule9])
# symulacja działania sterownika
tipper_simulation = ctrl.ControlSystemSimulation(tipper_ctrl)
# ustalamy wejście ostre (crisp)
tipper_simulation.input['service_quality'] = 10
tipper_simulation.input['food_quality'] = 0
# fuzzyfikacja wejścia ostrego - zamiana go na wejście rozmyte
# podstawienie rozmytego wejścia do reguł
# odczytanie z reguł rozmytego wyjścia
# defuzzyfikacja zmiennej wyjściowej
tipper_simulation.compute()
quality_of_service.view(sim=tipper_simulation)
quality_of_food.view(sim=tipper_simulation)
tip.view(sim=tipper_simulation)
print(tipper_simulation.output['tip'])
plt.show()



