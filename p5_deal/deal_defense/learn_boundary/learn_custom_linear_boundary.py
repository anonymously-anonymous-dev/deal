import numpy as np



# code to learn linear boundary between two sets of 2-D inputs
class Linear_Boundary_Learner():
    
    def __init__(self):
        self.w = None
        self.b = None
        return
    
    
    def fit(self, set_1: np.ndarray, set_2: np.ndarray, lr=0.01, epochs=1000):
        '''
        Get the median of set_1 and set_2 and interpolate between the straight line joining the two medians. The perpendicular bisector of this line is the initial linear boundary. 
        We then perform gradient descent to adjust the position of the linear boundary. 
        The loss is calculated as the distance of the points from the wrong side of the boundary. 
        For example, for points in set_1, if they are on the side of the boundary where set_2 is, then we calculate their distance from the boundary and sum it up to get the loss. 
        We do this for all points in set_1 and set_2 and sum up the losses to get the total loss. We then perform gradient descent to minimize this loss and find the optimal linear boundary that separates set_1 and set_2.
        '''
        
        set_1_median = np.median(set_1, axis=0)
        set_2_median = np.median(set_2, axis=0)
        
        interpolated_line_slope = (set_2_median[1] - set_1_median[1]) / (set_2_median[0] - set_1_median[0] + 1e-8)
        interpolated_line_intercept = set_1_median[1] - interpolated_line_slope * set_1_median[0]
        
        # The slope of the perpendicular bisector is the negative reciprocal of the slope of the interpolated line
        if interpolated_line_slope == 0:
            self.w = np.array([0, 1])
            self.b = -set_1_median[1]
        elif np.isinf(interpolated_line_slope):
            self.w = np.array([1, 0])
            self.b = -set_1_median[0]
        else:
            perpendicular_slope = -1 / interpolated_line_slope
            self.w = np.array([perpendicular_slope, -1])
            self.b = set_1_median[1] - perpendicular_slope * set_1_median[0]
        self.perpendicular_slope = perpendicular_slope
        perpendicular_intercept = set_1_median[1] - perpendicular_slope * set_1_median[0]
        
        # The perpendicular bisector must pass through the point of set_1 closest to the median of set_2. therefore set perpendicular_intercept accordingly
        distances = np.linalg.norm(set_1 - set_2_median, axis=1)
        closest_point_index = np.argmin(distances)
        closest_point = set_1[closest_point_index]
        self.perpendicular_intercept = closest_point[1] - perpendicular_slope * closest_point[0]
        # self.b += self.w[0] * closest_point[0] + self.w[1] * closest_point[1]
        
        # min_point, max_point = min(np.min(set_1[:,0]), np.min(set_2[:,0]))-1, max(np.max(set_1[:,0]), np.max(set_2[:,0]))+1
        # xis = np.arange(min_point, max_point, (max_point - min_point)/100)
        # for xi in xis:
            
        return
    
    def get_perpendicular_line_for_matplotlib(self, x_range):
        return np.array([x_range, self.perpendicular_slope*x_range + self.perpendicular_intercept])
    
    
    