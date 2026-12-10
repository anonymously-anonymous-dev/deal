import numpy as np



# code to learn linear boundary between two sets of 2-D inputs
class Linear_Boundary_Learner():
    
    def __init__(self):
        self.w = None
        self.b = None
        return
    
    
    def fit(self, set_1: np.ndarray, set_2: np.ndarray, ellipse_center_x, ellipse_center_y, ellipse_width, ellipse_height, ellipse_angle_degrees, lr=0.01, epochs=1000):
        """
        Docstring for fit
        
        :param self: Description
        :param set_1: In distribution labels with labels=0.
        :type set_1: np.ndarray
        :param set_2: Out of distribution labels with labels=1.
        :type set_2: np.ndarray
        :param ellipse_center_x: Description
        :param ellipse_center_y: Description
        :param ellipse_width: Description
        :param ellipse_height: Description
        :param ellipse_angle_degrees: Description
        :param lr: Description
        :param epochs: Description
        """
        
        X = np.concatenate([set_1, set_2], axis=0)
        y = np.concatenate([np.zeros(len(set_1)), np.ones(len(set_2))], axis=0)
        self.fit_boundary(X, y, lr=lr, epochs=epochs)
        
        set_1_mean = np.mean(set_1, axis=0)
        set_2_mean = np.mean(set_2, axis=0)
        
        # # boundary must pass through the set_1 point closest to set_2_median with the same slope
        # closest_point = set_2[np.argmin(np.linalg.norm(set_2 - set_1_mean, axis=1))]
        # # closest_point = self.find_closes_point_of_ellipse_to_set(ellipse_center_x, ellipse_center_y, ellipse_width, ellipse_height, ellipse_angle_degrees, set_2_median.reshape(1, -1))[0]
        # b_step = 0.001
        # for i in range(epochs):
        #     if closest_point @ self.w + self.b > 0:
        #         self.b -= b_step
        #     else:
        #         self.b += b_step
        
        self.closest_point = set_2[np.argsort(np.linalg.norm(set_2-set_1_mean, axis=1))[int(0.1*len(set_2))]]
        # direction_vector = closest_point - set_1_mean
        # direction_vector = direction_vector / np.linalg.norm(direction_vector)
        margin = 0.# * np.linalg.norm(set_2_median - set_1_median)
        self.b = -1 * np.dot(self.w, self.closest_point)
        
        return
    
    
    def find_closes_point_of_ellipse_to_set(self, ellipse_center_x, ellipse_center_y, ellipse_width, ellipse_height, ellipse_angle_degrees, set_points):
        # find the closest point on the ellipse to each point in the set
        ellipse_angle = np.radians(ellipse_angle_degrees)
        cos_angle = np.cos(ellipse_angle)
        sin_angle = np.sin(ellipse_angle)
        closest_points = []
        for point in set_points:
            # translate point to ellipse center
            translated_point = point - np.array([ellipse_center_x, ellipse_center_y])
            # rotate point by negative ellipse angle
            rotated_point = np.array([
                cos_angle * translated_point[0] + sin_angle * translated_point[1],
                -sin_angle * translated_point[0] + cos_angle * translated_point[1]
            ])
            # find closest point on axis-aligned ellipse
            if rotated_point[0] == 0 and rotated_point[1] == 0:
                closest_points.append(np.array([ellipse_center_x, ellipse_center_y]))
                continue
            scale = np.sqrt((rotated_point[0] / (ellipse_width/2))**2 + (rotated_point[1] / (ellipse_height/2))**2)
            closest_on_ellipse = rotated_point / scale
            # rotate back the closest point
            closest_rotated_back = np.array([
                cos_angle * closest_on_ellipse[0] - sin_angle * closest_on_ellipse[1],
                sin_angle * closest_on_ellipse[0] + cos_angle * closest_on_ellipse[1]
            ])
            # translate back to original position
            closest_final = closest_rotated_back + np.array([ellipse_center_x, ellipse_center_y])
            closest_points.append(closest_final)
        return np.array(closest_points)
    
    
    def get_line_for_matplotlib(self, x_range):
        if self.w[1] == 0:
            return np.array([[-self.b/self.w[0], -self.b/self.w[0]], x_range])
        slope = -self.w[0]/self.w[1]
        intercept = -self.b/self.w[1]
        return np.array([x_range, slope*x_range + intercept])
    
    
    def fit_boundary(self, X, y, lr=0.01, epochs=1000):
        n_samples, n_features = X.shape
        self.w = np.zeros(n_features)
        self.b = 0
        
        for epoch in range(epochs):
            linear_output = np.dot(X, self.w) + self.b
            y_predicted = np.where(linear_output >= 0, 1, 0)
            
            dw = (1 / n_samples) * np.dot(X.T, (y_predicted - y))
            db = (1 / n_samples) * np.sum(y_predicted - y)
            
            self.w -= lr * dw
            self.b -= lr * db
            
        return
    
    
    def predict(self, X):
        linear_output = np.dot(X, self.w) + self.b
        y_predicted = np.where(linear_output >= 0, 1, 0)
        return y_predicted
    
    