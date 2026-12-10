import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from matplotlib.patches import Ellipse
import math



class Ellipse_Learner:
    
    def __init__(self, hardness: float=20, std_multiplier: float=3):
        self.configured = False
        self.circle_configured = False
        self.center_lies_below_the_learned_tanged = None
        self.hardness = hardness
        self.std_multiplier = std_multiplier
        self.lr = LinearRegression()
        return
    
    
    def sigmoid(self, value: float):
        return 1/(1+np.exp(-self.hardness * value))
    def get_ellipse(self):
        return Ellipse(xy=(self.center_x, self.center_y), width=self.width, height=self.height, angle=self.angle_degrees, edgecolor='orange', facecolor='none', linewidth=2)
    
    
    def configure(self, center_x, center_y, width, height, angle_degrees):
        
        self.configured = True
        
        self.center_x = center_x
        self.center_y = center_y
        self.width = width
        self.height = height
        self.angle_degrees = angle_degrees
        
        return
    
    
    def fit(self, limited_pa: np.ndarray):
        
        xs = limited_pa[:, 0:1]
        ys = limited_pa[:, 1:2]
        multiplied_ = limited_pa
        
        # self.ref_pcs -= np.median(self.ref_pcs, axis=0, keepdims=True)
        self.lr.fit(xs, ys)
        coefficients = self.lr.coef_
        self.original_theta = np.arctan2(coefficients[0, 0], 1)
        self.theta = self.original_theta
        if self.theta<0:
            self.theta += 2*np.pi
        if self.theta>(np.pi/4) and self.theta<=(3*np.pi/4):
            self.theta -= np.pi/2
        elif self.theta>(3*np.pi/4) and self.theta<=(5*np.pi/4):
            self.theta -= np.pi
        elif self.theta>(5*np.pi/4) and self.theta<=(7*np.pi/4):
            self.theta -= 3*np.pi/2
        self.matrix_multiplier = np.array([
            np.array([np.cos(self.theta), -np.sin(self.theta)]),
            np.array([np.sin(self.theta), np.cos(self.theta)])
        ]).astype(limited_pa.dtype)
        # self.matrix_multiplier = self.matrix_multiplier.astype(np.float32)
        self.inverse_matrix_multiplier = np.array([
            np.array([np.cos(-self.theta), -np.sin(-self.theta)]),
            np.array([np.sin(-self.theta), np.cos(-self.theta)])
        ])
        
        new_multiplied = multiplied_ @ self.matrix_multiplier
        
        center_x = np.median(xs)  # X-coordinate of the ellipse center
        center_y = np.median(ys)  # Y-coordinate of the ellipse center
        angle_degrees = (self.theta*180/np.pi)  # Rotation angle in degrees, anti-clockwise
        width = self.std_multiplier * np.std(new_multiplied[:,0])
        height = self.std_multiplier * np.std(new_multiplied[:,1])
        
        self.configure(center_x, center_y, width, height, angle_degrees)
        
        self.center = np.array([self.center_x, self.center_y]).reshape(1,2)
        self.right_most_point = np.dot(np.array([width/2, 0]).reshape(1, 2), self.inverse_matrix_multiplier) + self.center
        self.left_most_point = np.dot(np.array([-width/2, 0]).reshape(1, 2), self.inverse_matrix_multiplier) + self.center
        if self.right_most_point[0,0]<self.left_most_point[0,0]:
            right_most_point = self.left_most_point.copy()
            self.left_most_point = self.right_most_point.copy()
            self.right_most_point = right_most_point.copy()
        self.ellipse_slope = (self.right_most_point[0,1]-self.left_most_point[0,1])/(self.right_most_point[0,0]-self.left_most_point[0,0])
        self.intercept = self.left_most_point[0,1] - self.ellipse_slope*self.left_most_point[0,0]
        
        if self.width==0 or self.height==0:
            assert False, "Width and Height of the ellipse cannot be zero."
        
        return
    
    
    def readjust_center(self, new_center):
        self.center_x = new_center[0]
        self.center_y = new_center[1]
        self.center = np.array([self.center_x, self.center_y]).reshape(1,2)
        self.right_most_point = np.dot(np.array([self.width/2, 0]).reshape(1, 2), self.inverse_matrix_multiplier) + self.center
        self.left_most_point = np.dot(np.array([-self.width/2, 0]).reshape(1, 2), self.inverse_matrix_multiplier) + self.center
        if self.right_most_point[0,0]<self.left_most_point[0,0]:
            right_most_point = self.left_most_point.copy()
            self.left_most_point = self.right_most_point.copy()
            self.right_most_point = right_most_point.copy()
        self.ellipse_slope = (self.right_most_point[0,1]-self.left_most_point[0,1])/(self.right_most_point[0,0]-self.left_most_point[0,0])
        self.intercept = self.left_most_point[0,1] - self.ellipse_slope*self.left_most_point[0,0]
        return
    
    
    def __find_ellipse_tangent(self, x0, y0):
        """
        Finds the equation of the tangent line to an ellipse at a given point.

        Args:
            x0 (float): x-coordinate of the point on the ellipse.
            y0 (float): y-coordinate of the point on the ellipse.
            a (float): Length of the semi-major axis.
            b (float): Length of the semi-minor axis.
            h (float, optional): x-coordinate of the ellipse's center. Defaults to 0.
            k (float, optional): y-coordinate of the ellipse's center. Defaults to 0.

        Returns:
            tuple: A tuple containing (slope, intercept) of the tangent line.
        """
        
        a = self.width
        b = self.height
        h = self.center_x
        k = self.center_y
        
        # Calculate the slope of the tangent at (x0, y0)
        # Handle division by zero if y0 == k and a non-vertical tangent is expected
        if np.isclose(y0, k) and not np.isclose(x0, h): # Horizontal tangent at (x0, k)
            slope = 0.0
        elif np.isclose(x0, h) and not np.isclose(y0, k): # Vertical tangent at (h, y0)
            # Slope is undefined, representing a vertical line x = x0
            return np.inf, x0 # Return infinity for slope and x-intercept
        elif np.isclose(a, 0) or np.isclose(b, 0): # Degenerate ellipse
            raise ValueError("Semi-axes 'a' and 'b' must be non-zero.")
        else:
            slope = - (b**2 * (x0 - h)) / (a**2 * (y0 - k))

        # Calculate the y-intercept
        intercept = y0 - slope * x0

        return slope, intercept
    
    
    def find_ellipse_tangent(self, px, py):
        """
        Calculates the slope (m) and y-intercept (c) of the tangent line 
        to a rotated ellipse at a specific point (px, py).

        Args:
            center_x, center_y: Center coordinates of the ellipse.
            width, height: Full width and height of the ellipse.
            angle_degrees: Rotation angle of the ellipse in degrees.
            px, py: The point on the ellipse where the tangent is needed.

        Returns:
            A tuple (slope, intercept) of the tangent line in the form y = slope * x + intercept.
            Returns (None, px) if the tangent is vertical (undefined slope).
        """
        
        width = self.width
        height = self.height
        center_x = self.center_x
        center_y = self.center_y
        angle_degrees = self.angle_degrees
        
        # 1. Convert angle to radians for NumPy and get semi-axes
        angle_rad = np.deg2rad(angle_degrees)
        a = width / 2.0  # semi-major or semi-minor axis
        b = height / 2.0 # semi-major or semi-minor axis

        # 2. Translate point and center to the origin
        # This transforms the point (px, py) to (Tx, Ty) relative to the origin
        Tx = px - center_x
        Ty = py - center_y

        # 3. Inverse Rotate the translated point to align with axes
        # We rotate by -angle_rad
        cos_angle = np.cos(-angle_rad)
        sin_angle = np.sin(-angle_rad)
        
        # The point in the standard (non-rotated) ellipse coordinate system (X, Y)
        X = Tx * cos_angle - Ty * sin_angle
        Y = Tx * sin_angle + Ty * cos_angle

        # 4. Calculate the slope in the standard system
        # Equation: X^2/a^2 + Y^2/b^2 = 1. Derivative dY/dX = - (b^2 * X) / (a^2 * Y)
        if abs(Y) < 1e-9:
            # Vertical tangent in the standard system, which becomes a rotated vertical tangent
            slope_std = None
        else:
            slope_std = - (b**2 * X) / (a**2 * Y)
            
        # 5. Transform the slope back to the original coordinate system
        # The transformation formula for slopes under rotation (from Stack Overflow link):
        # m_orig = (m_std + tan(angle_rad)) / (1 - m_std * tan(angle_rad))
        tan_angle = np.tan(angle_rad)

        if slope_std is None:
            # If std tangent is vertical, orig tangent slope is -cot(angle_rad)
            if abs(tan_angle) < 1e-9:
                # If angle is 0 or 180 deg, tangent stays vertical
                final_slope = None
            else:
                final_slope = -1.0 / tan_angle
        else:
            # Apply the slope rotation formula
            denominator = 1 - slope_std * tan_angle
            if abs(denominator) < 1e-9:
                # Vertical tangent in the original system
                final_slope = None
            else:
                final_slope = (slope_std + tan_angle) / denominator

        # 6. Calculate the intercept using the point-slope form
        # y - py = m * (x - px)  =>  y = m*x + (py - m*px)
        if final_slope is None:
            # For a vertical line, we return the x-intercept (which is px)
            final_intercept = px
        else:
            final_intercept = py - final_slope * px

        return final_slope, final_intercept
    
    
    def move_this_point_to_ellipse_boundary(self, point_x, point_y, n_points_to_check: int=100):
        
        x_intervals = (point_x-self.center_x)/n_points_to_check; y_intervals = (point_y-self.center_y)/n_points_to_check
        multiple_x_values = np.arange(self.center_x, point_x+x_intervals, x_intervals)
        multiple_y_values = np.arange(self.center_y, point_y+y_intervals, y_intervals)
        
        closest_x, closest_y = None, None
        for i in range(n_points_to_check):
            label = self.predict(multiple_x_values[i], multiple_y_values[i])
            if label>0.5:
                closest_x = multiple_x_values[i]
                closest_y = multiple_y_values[i]
                break
            
        return closest_x, closest_y
    
    
    def fit_tangent(self, ood_points: np.ndarray):
        
        point_x = ood_points[0]
        point_y = ood_points[1]
        
        line_slope = (self.center_y-point_y)/(self.center_x-point_x)
        line_y_intercept = self.center_y - line_slope*self.center_x
        
        if self.predict(point_x, point_y, use_tangent=False)<0.5:
            # assert False
            closest_x, closest_y = point_x, point_y
        # if self.predict(point_x+point_x/10, point_y, use_tangent=False)<0.5:
        #     assert False
        else:
            closest_x, closest_y = self.move_this_point_to_ellipse_boundary(point_x, point_y, n_points_to_check=1000)
        
        # self.tangent_m, self.tangent_c = self.find_ellipse_tangent(closest_x, closest_y)
        self.tangent_m = -1*(self.center_x-closest_x)/(self.center_y-closest_y)
        self.tangent_c = closest_y - self.tangent_m*closest_x
        
        # ly = self.tangent_m*self.left_most_point[0,0] + self.tangent_c
        # ry = self.tangent_m*self.right_most_point[0,0] + self.tangent_c
        # self.points_for_tangent = np.array([[self.left_most_point[0,0], ly],[self.right_most_point[0,0], ry]])
        
        diff_x = np.abs(self.left_most_point[0,0]-self.right_most_point[0,0])
        x_points = np.arange(closest_x-diff_x, closest_x+diff_x, diff_x/20)
        y_points = self.tangent_m * x_points + self.tangent_c
        
        x_points = x_points[np.abs(y_points-closest_y)<2*self.height]
        y_points = y_points[np.abs(y_points-closest_y)<2*self.height]
        y_points = y_points[np.abs(x_points-closest_x)<2*self.width]
        x_points = x_points[np.abs(x_points-closest_x)<2*self.width]
        
        # lx, rx = closest_x-diff_x, closest_x+diff_x
        # ly = self.tangent_m*lx+self.tangent_c
        # ry = self.tangent_m*rx+self.tangent_c
        self.points_for_tangent = np.stack([x_points,y_points], axis=1)
        
        predicted_y = self.tangent_m*self.center_x+self.tangent_c
        if predicted_y>=self.center_y: self.center_lies_below_the_learned_tanged = True
        else: self.center_lies_below_the_learned_tanged = False
        
        # self.circle_radius = ((closest_x-self.center_x)**2 + (closest_x-self.center_y)**2)**0.5
        # self.center_x_of_circle = closest_x - 2*(closest_x-self.center_x)/self.circle_radius
        # self.center_y_of_circle = closest_x - 2*(closest_y-self.center_y)/self.circle_radius
        # self.circle_radius *= 2
        
        self.circle_configured = True
        
        return
    
    
    def calculate_the_radius_from_normalized_ellipse(self, point_x, point_y):
        """
        Checks if a point is inside an ellipse.
        
        Args:
            point_x, point_y (float): Coordinates of the point to check.
            
        Returns:
            bool: True if the point is inside or on the ellipse, False otherwise.
        """
        # 1. Translate the point
        translated_x = point_x - self.center_x
        translated_y = point_y - self.center_y
        
        # 2. Rotate the point (negative angle for counter-clockwise rotation)
        angle_rad = math.radians(-self.angle_degrees)
        rotated_x = translated_x * math.cos(angle_rad) - translated_y * math.sin(angle_rad)
        rotated_y = translated_x * math.sin(angle_rad) + translated_y * math.cos(angle_rad)
        
        # Calculate semi-axes
        semi_major_axis = self.width / 2
        semi_minor_axis = self.height / 2
        
        # 3. Check the ellipse equation
        value_1 = (rotated_x**2/semi_major_axis**2)
        value_2 = (rotated_y**2/semi_minor_axis**2)
        value = value_1 + value_2
        
        return value
    
    
    def predict(self, point_x, point_y, use_tangent: bool=True):
        
        # if point_x and point_y are not arrays, but floats, convert them to arrays
        if not isinstance(point_x, np.ndarray):
            point_x = np.array([point_x])
        if not isinstance(point_y, np.ndarray):
            point_y = np.array([point_y])
        
        radius_original = self.calculate_the_radius_from_normalized_ellipse(point_x, point_y)
        label = self.sigmoid(radius_original-1)
        
        if (self.center_lies_below_the_learned_tanged is not None) and (use_tangent):
            predicted_y = self.tangent_m*point_x + self.tangent_c
            label_2 = self.sigmoid(point_y-predicted_y if self.center_lies_below_the_learned_tanged else predicted_y-point_y)
            
            label_correction_condition = (label_2<=0.5) & (label>0.5)
            # Only apply correction if it affects less than 20% of the points
            label[label_correction_condition] = label_2[label_correction_condition] #if np.mean(label_correction_condition)<0.2 else label[label_correction_condition]
            
        label[label<=0.5] = 0
        label[label>0.5] = 1
        
        return label
    
    

class Multi_Ellipse_Learner:
    
    def __init__(self, num_of_ellipses: int=1, hardness: float=20, std_multiplier: float=3):
        
        self.num_of_ellipses = num_of_ellipses
        self.hardness = hardness
        
        self.ellipses = []
        for i in range(num_of_ellipses):
            self.ellipses.append(Ellipse_Learner(hardness=hardness, std_multiplier=std_multiplier))
        self.ellipse_ph = Ellipse_Learner(hardness=hardness, std_multiplier=std_multiplier)
        
        self.clusterer = KMeans(n_clusters=num_of_ellipses)
        self.tangent_configured = False
            
        return
    
    
    def sigmoid(self, value: float):
        return 1/(1+np.exp(-self.hardness * value))
    
    
    def fit(self, ref_points: np.ndarray):
        self.mean_ref_points = np.mean(ref_points, axis=0, keepdims=True)
        self.clusterer.fit(ref_points)
        self.ref_labels = self.clusterer.labels_.copy()
        for i, ellipse in enumerate(self.ellipses):
            ellipse.fit(ref_points[self.ref_labels==i])
        return
    
    
    def __fit_tangent(self, ood_points: np.ndarray):
        
        self.mean_ood_points = np.mean(ood_points, axis=0, keepdims=True)
        
        dir_x = (self.mean_ref_points-self.mean_ood_points)[0,0]
        
        e0_p = self.ellipses[0].left_most_point if dir_x<0 else self.ellipses[0].right_most_point
        e1_p = self.ellipses[1].left_most_point if dir_x<0 else self.ellipses[1].right_most_point
        
        self.tangent_m = (e1_p[0,1]-e0_p[0,1])/(e1_p[0,0]-e0_p[0,0])
        self.tangent_c = e1_p[0,1] - self.tangent_m * e1_p[0,0]
        self.tangent_configured = True
        
        return
    
    
    def __predict(self, points_xy, use_tangent: bool=True):
        point_x = points_xy[:, 0]
        point_y = points_xy[:, 1]
        labels = []
        for i, ellipse in enumerate(self.ellipses):
            labels_ = ellipse.predict(point_x, point_y, use_tangent=False)
            labels.append(labels_)
        labels = np.min(np.array(labels), axis=0)
        return labels
    
    
    def predict(self, points_xy, use_tangent: bool=True):
        
        point_x = points_xy[:, 0]
        point_y = points_xy[:, 1]
        
        if not isinstance(point_x, np.ndarray):
            point_x = np.array([point_x])
        if not isinstance(point_y, np.ndarray):
            point_y = np.array([point_y])
        
        if self.tangent_configured:
            predicted_y = self.tangent_m*point_x + self.tangent_c
            labels = self.sigmoid(predicted_y-point_y)
        else:
            labels = []
            for i, ellipse in enumerate(self.ellipses):
                labels_ = ellipse.predict(point_x, point_y, use_tangent=False)
                labels.append(labels_)
            labels = np.min(np.array(labels), axis=0)
            labels = 1 - labels
        
        return labels
    
    
    def get_ellipse(self):
        return [ellipse.get_ellipse() for ellipse in self.ellipses]
    
    
    