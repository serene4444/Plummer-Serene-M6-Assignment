import csv
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn import metrics

input_file = 'data/sales.csv'
file_reader = csv.reader(open(input_file, 'r'), delimiter=',')
X = []
for count, row in enumerate(file_reader):
    if not count:
        names = row[1:]
        continue
    X.append([float(x) for x in row[1:]])
X = np.array(X)

#define the number of clusters
num_clusters = 9
#create k-means object
kmeans = KMeans(init='k-means++', n_clusters=num_clusters, n_init=10)
#train the k-means clustering model
kmeans.fit(X)

#extract and print the centers of the 9 clusters
cluster_centers = kmeans.cluster_centers_
print("Cluster Centers: \n", cluster_centers)

#create two subsets from data and centers of only second and third attributes
X_2d = X[:, 1:3]
cluster_centers_2d = cluster_centers[:, 1:3]

#train a separate k-means model on the 2D data for visualization
kmeans_2d = KMeans(init='k-means++', n_clusters=num_clusters, n_init=10)
kmeans_2d.fit(X_2d)

#step size of the mesh - adjusted for the data range
step_size = 100

#define the grid of points using the sub-dataset X_2d
x_min, x_max = X_2d[:, 0].min() - 1, X_2d[:, 0].max() + 1
y_min, y_max = X_2d[:, 1].min() - 1, X_2d[:, 1].max() + 1
x_vals, y_vals = np.meshgrid(np.arange(x_min, x_max, step_size), np.arange(y_min, y_max, step_size))

#predict the outputs for all the points on the grid using the trained kmeans_2d model
output = kmeans_2d.predict(np.c_[x_vals.ravel(), y_vals.ravel()])

#plot all output values and color each region
output = output.reshape(x_vals.shape)
plt.figure()
plt.clf()
plt.imshow(output, interpolation='nearest', extent=(x_vals.min(), x_vals.max(), y_vals.min(), y_vals.max()), cmap=plt.cm.Paired, aspect='auto', origin='lower')

#overlay input data points on top of these colored regions
plt.scatter(X_2d[:, 0], X_2d[:, 1], marker='.', s=30, linewidths=1, color='black', zorder=11)

#plot the centers of the clusters obtained using the k-means algorithm
plt.scatter(cluster_centers_2d[:,0], cluster_centers_2d[:,1], marker='o', s=210, linewidths=4, color='black', zorder=12, facecolors='black')

plt.title('Boundaries and Cluster Centers')
plt.xlim(x_min, x_max)
plt.ylim(y_min, y_max)
plt.xticks(())
plt.yticks(())
plt.show()