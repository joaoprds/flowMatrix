import numpy as np
import pandas as pd


# Generate a random flow matrix representing the number of people moving from one place to another
n = 5 # number of locations (modifiable)
flow_matrix = np.random.randint(0, 100, size=(n, n))


# Compute total outflow (sum across rows)
total_outflow = np.sum(flow_matrix, axis=1)


# Compute total inflow (sum across columns)
total_inflow = np.sum(flow_matrix, axis=0)


# Compute net balance per location
balance = total_inflow - total_outflow


# Compute global flow statistics
total_flow = np.sum(flow_matrix)
average_flow = np.mean(flow_matrix)
max_flow = np.max(flow_matrix)
min_flow = np.min(flow_matrix)


# Identify busiest origin (max outflow) and destination (max inflow)
busiest_origin = np.argmax(total_outflow)
busiest_destination = np.argmax(total_inflow)


# Create report table
locations = [f"Location {i+1}" for i in range(n)]
report = pd.DataFrame({
'Inflow': total_inflow,
'Outflow': total_outflow,
'Balance': balance
}, index=locations)


# Display results
print("=== FLOW MATRIX (People moving i → j) ===\n")
print(pd.DataFrame(flow_matrix, index=locations, columns=locations))
print("\n=== SUMMARY REPORT ===\n")
print(report)
print("\n=== GLOBAL STATISTICS ===")
print(f"Total movement across all routes: {total_flow}")
print(f"Average flow between locations: {average_flow:.2f}")
print(f"Highest single flow value: {max_flow}")
print(f"Lowest single flow value: {min_flow}")
print(f"Busiest origin (max outflow): {locations[busiest_origin]}")
print(f"Busiest destination (max inflow): {locations[busiest_destination]}")