from _0_general_ML.configurations.model_config_1 import model_configurations



cifar10_model_configuration_non_sota = {
    'model_architecture': 'cifar10_resnet18',
    'learning_rate': 1e-2,
    'loss_fn': 'crossentropy',
    'epochs': 50,
    'batch_size': 256,
    'optimizer': 'sgd',
    'momentum': 0.9,
    'weight_decay': 5e-4,
    'patience': 70,
}


cifar100_model_configuration_non_sota = {
    'model_architecture': 'cifar100_resnet18',
    'learning_rate': 1e-2,
    'loss_fn': 'crossentropy',
    'epochs': 100,
    'batch_size': 256,
    'optimizer': 'sgd',
    'momentum': 0.9,
    'weight_decay': 5e-4,
    'patience': 70,
}


gtsrb_model_configuration_non_sota = {
    'model_architecture': 'resnet18_gtsrb',
    'learning_rate': 1e-2,
    'loss_fn': 'crossentropy',
    'epochs': 50,
    'batch_size': 256,
    'optimizer': 'adam',
    'momentum': 0.9,
    'weight_decay': 5e-4,
    'patience': 50,
}


small_imagenet_model_configuration_resnet18 = {
    'model_architecture': 'smaller_imagenet_resnet18',
    'learning_rate': 1e-3,
    'loss_fn': 'crossentropy',
    'epochs': [30],
    'batch_size': 128,
    'optimizer': 'sgd',
    'momentum': 0.9,
    'weight_decay': 5e-4,
    'patience': 150,
}


# some configurations for TM2 and TM3
mnist_fashion_model_configuration = {
    'model_architecture': 'mnist_cnn',
    'learning_rate': 1e-2,
    'loss_fn': 'crossentropy',
    'epochs': 50,
    'batch_size': 1024,
    'optimizer': 'adam',
    'momentum': 0.9,
    'weight_decay': 5e-4,
    'patience': 50,
    'old_dataset_name': 'mnist',
    'new_dataset_name': 'fashion_mnist',
    'train_size': 5000,
}
cifar10_gtsrb_model_configuration = {
    'model_architecture': 'cifar10_resnet18',
    'learning_rate': 1e-2,
    'loss_fn': 'crossentropy',
    'epochs': 200,
    'batch_size': 512,
    'optimizer': 'sgd',
    'momentum': 0.9,
    'weight_decay': 5e-4,
    'patience': 150,
    'old_dataset_name': 'cifar10',
    'new_dataset_name': 'gtsrb',
    'train_size': 5000,
}
cifar10_mnist_model_configuration = {
    'model_architecture': 'cifar10_resnet18',
    'learning_rate': 1e-2,
    'loss_fn': 'crossentropy',
    'epochs': 200,
    'batch_size': 512,
    'optimizer': 'sgd',
    'momentum': 0.9,
    'weight_decay': 5e-4,
    'patience': 150,
    'old_dataset_name': 'cifar10',
    'new_dataset_name': 'mnist3',
    'train_size': 2000,
}
cifar100_cifar10_model_configuration = {
    'model_architecture': 'cifar100_resnet18',
    'learning_rate': 1e-2,
    'loss_fn': 'crossentropy',
    'epochs': 100,
    'batch_size': 512,
    'optimizer': 'sgd',
    'momentum': 0.9,
    'weight_decay': 5e-4,
    'patience': 150,
    'old_dataset_name': 'cifar100',
    'new_dataset_name': 'cifar10',
    'train_size': 5000,
}
tiny_imagenet_cifar100_model_configuration = {
    'model_architecture': 'tiny_imagenet_resnet18',
    'learning_rate': 1e-3,
    'loss_fn': 'crossentropy',
    'epochs': [30],
    'batch_size': 128,
    'optimizer': 'sgd',
    'momentum': 0.9,
    'weight_decay': 5e-4,
    'patience': 150,
    'old_dataset_name': 'tiny_imagenet',
    'new_dataset_name': 'cifar100',
    'train_size': 10000,
    'finetune_settings': {
        'epochs': 15,
        'finetune_layers': 8
    }
}
imagenet_tinyimagenet_model_configuration = {
    'model_architecture': 'kaggle_imagenet_resnet18',
    'learning_rate': 1e-3,
    'loss_fn': 'crossentropy',
    'epochs': [30],
    'batch_size': 128,
    'optimizer': 'sgd',
    'momentum': 0.9,
    'weight_decay': 5e-4,
    'patience': 150,
    'old_dataset_name': 'smaller_imagenet',
    'new_dataset_name': 'tiny_imagenet',
    'train_size': 30000,
    'finetune_settings': {
        'epochs': 40,
        'finetune_layers': 3, #'all'
    }
}


local_model_configurations = {
    # toy settings
    'smaller_imagenet': small_imagenet_model_configuration_resnet18,
    # model finetune settings
    'cifar10_mnist': cifar10_mnist_model_configuration,
    'cifar100_cifar10': cifar100_cifar10_model_configuration,
    'tiny_imagenet_cifar100': tiny_imagenet_cifar100_model_configuration,
    'imagenet_tiny_imagenet': imagenet_tinyimagenet_model_configuration,
    # non standard settings
    'cifar10_non_sota': cifar10_model_configuration_non_sota,
    'gtsrb_non_sota': gtsrb_model_configuration_non_sota,
    }
    
    
# Update model configurations
model_configurations.update(local_model_configurations)

