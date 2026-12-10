from .imagenet import Kaggle_Imagenet



class Smaller_Imagenet(Kaggle_Imagenet):
    
    def __init__(self, preferred_size = (64, 64), data_means=[0.485, 0.456, 0.406], data_stds=[0.229, 0.224, 0.225], **kwargs):
        super().__init__(preferred_size, data_means, data_stds, **kwargs)
        return
    
    