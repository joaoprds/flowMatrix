import numpy as np
import pandas as pd
import networkx as nx
from sklearn.cluster import KMeans


# Step 1: Create random matrix
n = 10
flow_matrix = np.random.randint(0, 100, size=(n, n))


# Step 2: Convert to directed weighted graph
G = nx.from_numpy_array(flow_matrix, create_using=nx.DiGraph)


# Step 3: Compute centrality measures
degree_centrality = nx.degree_centrality(G)
betweenness = nx.betweenness_centrality(G, weight='weight')
closeness = nx.closeness_centrality(G, distance='weight')


# Step 4: Compute inflow/outflow for clustering
total_outflow = np.sum(flow_matrix, axis=1)
total_inflow = np.sum(flow_matrix, axis=0)


# Step 5: Apply KMeans clustering to group similar locations
features = np.column_stack((total_inflow, total_outflow))
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
labels = kmeans.fit_predict(features)


# Step 6: Combine results into a single DataFrame
locations = [f"Location {i+1}" for i in range(n)]
report = pd.DataFrame({
'Inflow': total_inflow,
'Outflow': total_outflow,
'Degree Centrality': list(degree_centrality.values()),
'Betweenness': list(betweenness.values()),
'Closeness': list(closeness.values()),
'Cluster': labels
}, index=locations)


# Step 7: Display output
print("=== GRAPH AND CLUSTER ANALYSIS ===\n")
print(report)
print("\nCluster centroids (inflow vs outflow):")
print(kmeans.cluster_centers_)