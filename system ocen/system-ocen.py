
import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import matplotlib.pyplot as plt

# Define fuzzy variables
size = ctrl.Antecedent(np.arange(0, 101, 1), 'size')
price = ctrl.Antecedent(np.arange(0, 101, 1), 'price')
location = ctrl.Antecedent(np.arange(0, 101, 1), 'location')
amenities = ctrl.Antecedent(np.arange(0, 101, 1), 'amenities')
attractiveness = ctrl.Consequent(np.arange(0, 11, 1), 'attractiveness')

# Define membership functions for inputs
size['small'] = fuzz.trapmf(size.universe, [0, 0, 25, 50])
size['medium'] = fuzz.trimf(size.universe, [25, 50, 75])
size['large'] = fuzz.trapmf(size.universe, [50, 75, 100, 100])

price['low'] = fuzz.trapmf(price.universe, [0, 0, 25, 50])
price['medium'] = fuzz.trimf(price.universe, [25, 50, 75])
price['high'] = fuzz.trapmf(price.universe, [50, 75, 100, 100])

location['poor'] = fuzz.gaussmf(location.universe, 25, 10)
location['average'] = fuzz.gaussmf(location.universe, 50, 10)
location['excellent'] = fuzz.gaussmf(location.universe, 75, 10)

amenities['poor'] = fuzz.zmf(amenities.universe, 0, 50)
amenities['average'] = fuzz.trimf(amenities.universe, [25, 50, 75])
amenities['excellent'] = fuzz.smf(amenities.universe, 50, 100)

# Define membership functions for output
attractiveness['low'] = fuzz.trapmf(attractiveness.universe, [0, 0, 2, 5])
attractiveness['medium'] = fuzz.trimf(attractiveness.universe, [2, 5, 8])
attractiveness['high'] = fuzz.trapmf(attractiveness.universe, [5, 8, 10, 10])

# Define fuzzy rules (expanded)
rule1 = ctrl.Rule(size['small'] & price['low'] & location['excellent'] & amenities['excellent'], attractiveness['medium'])
rule2 = ctrl.Rule(size['large'] & price['low'] & location['excellent'] & amenities['excellent'], attractiveness['high'])
rule3 = ctrl.Rule(size['medium'] & price['medium'] & location['average'] & amenities['average'], attractiveness['medium'])
rule4 = ctrl.Rule(size['small'] & price['high'] & location['poor'] & amenities['poor'], attractiveness['low'])
rule5 = ctrl.Rule(size['large'] & price['high'] & location['average'] & amenities['excellent'], attractiveness['medium'])
rule6 = ctrl.Rule(size['medium'] & price['low'] & location['average'] & amenities['excellent'], attractiveness['high'])
rule7 = ctrl.Rule(size['medium'] & price['low'] & location['poor'] & amenities['average'], attractiveness['medium'])
rule8 = ctrl.Rule(size['small'] & price['medium'] & location['poor'] & amenities['poor'], attractiveness['low'])
rule9 = ctrl.Rule(size['large'] & price['medium'] & location['average'] & amenities['excellent'], attractiveness['high'])
rule10 = ctrl.Rule(size['medium'] & price['medium'] & location['excellent'] & amenities['average'], attractiveness['medium'])
rule11 = ctrl.Rule(size['small'] & price['high'] & location['average'] & amenities['excellent'], attractiveness['medium'])
rule12 = ctrl.Rule(size['large'] & price['high'] & location['poor'] & amenities['poor'], attractiveness['low'])
rule13 = ctrl.Rule(size['large'] & price['medium'] & location['excellent'] & amenities['excellent'], attractiveness['high'])
rule14 = ctrl.Rule(size['small'] & price['low'] & location['average'] & amenities['poor'], attractiveness['medium'])
rule15 = ctrl.Rule(size['medium'] & price['medium'] & location['poor'] & amenities['average'], attractiveness['low'])

# Combine rules
attractiveness_ctrl = ctrl.ControlSystem([
    rule1, rule2, rule3, rule4, rule5,
    rule6, rule7, rule8, rule9, rule10,
    rule11, rule12, rule13, rule14, rule15
])
attractiveness_sim = ctrl.ControlSystemSimulation(attractiveness_ctrl)

# Input example values
attractiveness_sim.input['size'] = 20
attractiveness_sim.input['price'] = 40
attractiveness_sim.input['location'] = 15
attractiveness_sim.input['amenities'] = 20

# Compute result
attractiveness_sim.compute()
print(f"Predicted Attractiveness: {attractiveness_sim.output['attractiveness']}")

# Visualize results
size.view()
price.view()
location.view()
amenities.view()
attractiveness.view(sim=attractiveness_sim)


plt.show()