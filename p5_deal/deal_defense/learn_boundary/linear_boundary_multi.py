import numpy as np
from sklearn.cluster import KMeans


from .learn_linear_boundary import Linear_Boundary_Learner



class Multi_Linear_Boundary:
    
    def __init__(self, num_boundaries: int=1):
        
        self.num_boundaries = num_boundaries
        
        self.linear_boundaries = [Linear_Boundary_Learner()] * num_boundaries
            
        return
    
    
    def __fit(self, set_1: np.ndarray, set_2: np.ndarray, ellipse_center_x, ellipse_center_y, ellipse_width, ellipse_height, ellipse_angle_degrees, lr=0.01, epochs=1000):
        self.linear_boundaries[0].fit(set_1, set_2, ellipse_center_x, ellipse_center_y, ellipse_width, ellipse_height, ellipse_angle_degrees, lr=lr, epochs=epochs)
        return
    def __predict(self, X): return self.linear_boundaries[0].predict(X)
    
    
    def fit(self, set_1: np.ndarray, set_2: np.ndarray, ellipse_center_x, ellipse_center_y, ellipse_width, ellipse_height, ellipse_angle_degrees, lr=0.01, epochs=1000):
        """
        Docstring for fit
        
        :param self: Description
        :param set_1: Reference arrays
        :type set_1: np.ndarray
        :param set_2: Non reference arrays
        :type set_2: np.ndarray
        :param ellipse_center_x: Description
        :param ellipse_center_y: Description
        :param ellipse_width: Description
        :param ellipse_height: Description
        :param ellipse_angle_degrees: Description
        :param lr: Description
        :param epochs: Description
        """
        
        self.num_boundaries = min(len(set_2), self.num_boundaries)
        
        clusterer = KMeans(n_clusters=self.num_boundaries)
        clusterer.fit(np.concatenate([set_1, set_2], axis=0))
        
        set_1_labels = clusterer.labels_[:len(set_1)]
        set_2_labels = clusterer.labels_[len(set_1):]
        
        for l in clusterer.labels_:
            self.linear_boundaries[l].fit(set_1[set_1_labels==l], set_2[set_2_labels==l], ellipse_center_x, ellipse_center_y, ellipse_width, ellipse_height, ellipse_angle_degrees, lr=lr, epochs=epochs)
            
            
        # self.tangent_m = (self.linear_boundaries[0].closest_point[1]-self.linear_boundaries[1].closest_point[1])/(self.linear_boundaries[0].closest_point[0]-self.linear_boundaries[1].closest_point[0])
        # self.tangent_c = self.linear_boundaries[0].closest_point[1] - self.tangent_m * (self.linear_boundaries[0].closest_point[0])
        
        # mean_set_1 = np.mean(set_1[set_1_labels==l], axis=0)
        # self.label_multiplier = -1 if ((self.tangent_m*mean_set_1[0]+self.tangent_c)<mean_set_1[1]) else 1
        
        return
    
    
    def sigmoid(self, value: float):
        return 1/(1+np.exp(-5 * value))
    def __predict(self, X):
        predicted_y = self.tangent_m*X[:, 0] + self.tangent_c
        _labels = self.sigmoid(self.label_multiplier*(X[:, 1]-predicted_y))
        labels = np.ones_like(_labels); labels[_labels<=0.5] = 0
        return labels
    
    
    def predict(self, X):
        
        labels = []
        for boundary in self.linear_boundaries:
            labels.append(boundary.predict(X))
        
        return np.max(labels, axis=0)