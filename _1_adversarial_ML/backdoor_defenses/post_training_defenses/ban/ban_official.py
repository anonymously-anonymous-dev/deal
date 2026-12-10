import time
import numpy as np
import torch
import torch.nn as nn
from copy import deepcopy
from tqdm import tqdm
import torch.nn.functional as F


from _0_general_ML.data_utils.torch_dataset import Torch_Dataset
from _0_general_ML.data_utils.torch_subdataset import Limited_Dataset_Efficient
from _0_general_ML.model_utils.model_architectures.all_architectures import UNet
from _0_general_ML.model_utils.torch_model import Torch_Model
from _0_general_ML.model_utils.generalized_model_activations_wrapper import Dependable_Feature_Activations
from ..backdoor_defense import Backdoor_Detection_Defense
from .noisy_batch_norm import NoisyBatchNorm2d
from .noisy_layer_norm import NoisyLayerNorm

from utils_.torch_utils import get_data_samples_from_loader



def double_conv(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True)
    )


class UNet_MNIST(nn.Module):

    def __init__(self, out_channel, in_channels: int=3):
        super().__init__()
        self.dconv_down1 = double_conv(in_channels, 64)
        self.dconv_down2 = double_conv(64, 128)
        self.dconv_down3 = double_conv(128, 256)
        self.dconv_down4 = double_conv(256, 512)
        self.maxpool = nn.AvgPool2d(2)
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.dconv_up3 = double_conv(256 + 512, 256)
        self.dconv_up2 = double_conv(128 + 256, 128)
        self.dconv_up1 = double_conv(128 + 64, 64)
        self.conv_last = nn.Sequential(nn.Conv2d(64, out_channel, 1), nn.BatchNorm2d(out_channel),)
        self.resize_32 = nn.Upsample(size=(32, 32), mode='bilinear', align_corners=True)
        self.resize_28 = nn.Upsample(size=(28, 28), mode='bilinear', align_corners=True)
        return
    
    
    def forward(self, x):
        
        x = self.resize_32(x)
        
        conv1 = self.dconv_down1(x)
        x = self.maxpool(conv1)
        conv2 = self.dconv_down2(x)
        x = self.maxpool(conv2)
        conv3 = self.dconv_down3(x)
        x = self.maxpool(conv3)
        x = self.dconv_down4(x)
        x = self.upsample(x)
        x = torch.cat([x, conv3], dim=1)
        x = self.dconv_up3(x)
        x = self.upsample(x)
        x = torch.cat([x, conv2], dim=1)
        x = self.dconv_up2(x)
        x = self.upsample(x)
        x = torch.cat([x, conv1], dim=1)
        x = self.dconv_up1(x)
        out = self.conv_last(x)
        out = F.tanh(out)
        
        out = self.resize_28(out[:, :1, :, :])
        return out


class MaskGenerator(nn.Module):
    def __init__(self, init_mask) -> None:
        super().__init__()
        self._EPSILON = 1e-7
        # self.classifier = classifier
        self.mask_tanh = nn.Parameter(init_mask.clone().detach().requires_grad_(True))
        return
    
    def get_raw_mask(self):
        mask = nn.Tanh()(self.mask_tanh)
        bounded = mask / (2 + self._EPSILON) + 0.5
        return bounded
    
    

class BAN(Backdoor_Detection_Defense):
    
    def __init__(self, torch_model = None, defense_configuration = {}, verbose = False, **kwargs):
        
        self.original_data_never_to_be_used_and_just_to_save = deepcopy(torch_model.data)
        
        assert isinstance(torch_model, Torch_Model), f'Torch model should be instance of the class Torch_Model.'
        size_data = min(torch_model.data.train.__len__(), torch_model.data.test.__len__())
        size_data = min(50, size_data)
        size_data = 20 if (size_data * torch_model.data.num_classes) > 1000 else size_data
        limited_data = Limited_Dataset_Efficient(torch_model.data, size=size_data)
        torch_model.data = limited_data
        
        # toy settings for testing
        toy_local_defense_configuration = {
            'rob_lambda': 0.2,
            'mask_lambda': 0.25,
            'epochs': 30,
            'epsilon': 0.3,
        }
        local_defense_configuration = deepcopy(toy_local_defense_configuration)
        
        default_local_defense_configuration = {
            'rob_lambda': 0.5,
            'mask_lambda': 0.75,
            'epochs': 25,
            'epsilon': 0.3,
        }
        local_defense_configuration = deepcopy(default_local_defense_configuration)
        for key in local_defense_configuration.keys():
            if key not in defense_configuration.keys():
                defense_configuration[key] = local_defense_configuration[key]
        
        super().__init__(torch_model=torch_model, defense_configuration=defense_configuration, verbose=verbose, **kwargs)
        
        return
    
    
    def configure_defense(self, *args, defense_configuration = ..., **kwargs):
        
        super().configure_defense(*args, defense_configuration=defense_configuration, **kwargs)
        
        # self.latent_classifier = Dependable_Feature_Activations(self.torch_model, layer_numbers=[-3 if self.torch_model.data.data_name=='mnist' else -2], detach_output=False)
        self.latent_classifier = Dependable_Feature_Activations(self.torch_model, layer_numbers=[-2 if self.torch_model.data.data_name=='mnist' else -1], feature_types='inputs', detach_output=False)
        self.preferred_size = self.torch_model.data.preferred_size
        self.batch_size = self.torch_model.model_configuration['batch_size']
        self.device = self.torch_model.device
        self.num_channels = self.torch_model.data.channels
        self.num_classes = self.torch_model.data.num_classes
        
        return
    
    
    def defend(self):
        
        # =========================
        # Variables
        # =========================
        lr = 0.005
        steps = 30
        schedule = [100, 150]
        eps = 0.3
        epoch = 25
        # epoch = 100
        
        clean_test_loader = torch.utils.data.DataLoader(self.torch_model.data.test, batch_size=self.batch_size)
        clean_val_loader = clean_test_loader
        
        device = self.device
        # -------------------------

        # Step 2: prepare model, criterion, optimizer, and learning rate scheduler.
        
        # Replace normal batch norm layers with the noisy ones
        # net = getattr(models, args.arch)(num_classes=self.num_classes, norm_layer=NoisyBatchNorm2d).to(device)
        def replace_batchnorm2d_only(model):
            """
            Recursively replaces ONLY nn.BatchNorm2d layers in a PyTorch model.
            """
            for name, child in model.named_children():
                # Target only the 2D version of BatchNorm
                if isinstance(child, nn.BatchNorm2d):
                    num_features = child.num_features
                    # Define your specific 2D replacement layer here
                    replacement = NoisyBatchNorm2d(num_features=num_features)
                    # Swap the module
                    setattr(model, name, replacement)
                else:
                    # Continue traversing deeper nested blocks
                    replace_batchnorm2d_only(child)
            return model
        def replace_layernorm_only(model):
            """
            Recursively replaces ONLY nn.BatchNorm2d layers in a PyTorch model.
            """
            for name, child in model.named_children():
                # Target only the 2D version of BatchNorm
                if isinstance(child, nn.LayerNorm) and ('LayerNorm2d' in child._get_name()):
                    normalized_shape = child.normalized_shape
                    # Define your specific 2D replacement layer here
                    # replacement = NoisyLayerNorm(normalized_shape)
                    replacement = NoisyBatchNorm2d(num_features=normalized_shape)
                    # Swap the module
                    setattr(model, name, replacement)
                else:
                    # Continue traversing deeper nested blocks
                    replace_layernorm_only(child)
            return model
        self.final_model = Torch_Model(self.torch_model.data, model_configuration=self.torch_model.model_configuration)
        self.final_model.model.load_state_dict(self.torch_model.model.state_dict())
        net = replace_batchnorm2d_only(self.final_model.model)
        net = replace_layernorm_only(self.final_model.model)
        net.to(device)
        
        criterion = torch.nn.CrossEntropyLoss().to(device)
        optimizer = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=schedule, gamma=0.1)
        
        parameters = list(net.named_parameters())
        noise_params = [v for n, v in parameters if "neuron_noise" in n]
        noise_optimizer = torch.optim.SGD(noise_params, lr=eps/steps)
        
        # Step 3: train backdoored models
        for epoch in range(1, epoch):
            # lr = optimizer.param_groups[0]['lr']
            train_loss, train_acc = self.official_train(model=net, criterion=criterion, optimizer=optimizer, data_loader=clean_val_loader, noise_opt=noise_optimizer)
            scheduler.step()
            print(f'\rFinetuning, Loss: {train_loss:.4f}, Acc: {train_acc:.4f}', end='')
        print()
        
        self.final_model.model.load_state_dict(net.state_dict())
        self.final_model.model.eval()
        
        return
    
    
    def official_train(self, model, criterion, optimizer, data_loader, noise_opt):
        
        # ==============
        # Variables
        # ==============
        eps = 0.3
        steps = 30
        rob_lambda = 0.5
        
        device = self.device
        # --------------
        
        def sign_grad(model):
            noise = [param for name, param in model.named_parameters() if 'neuron_noise' in name]
            for p in noise:
                p.grad.data = torch.sign(p.grad.data)
            return
        def perturb(model, is_perturbed=True):
            for name, module in model.named_modules():
                if isinstance(module, NoisyBatchNorm2d):
                    module.perturb(is_perturbed=is_perturbed)
                if isinstance(module, NoisyLayerNorm):
                    module.perturb(is_perturbed=is_perturbed)
            return
        def include_noise(model):
            for name, module in model.named_modules():
                if isinstance(module, NoisyBatchNorm2d):
                    module.include_noise()
                if isinstance(module, NoisyLayerNorm):
                    module.include_noise()
            return
        def exclude_noise(model):
            for name, module in model.named_modules():
                if isinstance(module, NoisyBatchNorm2d):
                    module.exclude_noise()
                if isinstance(module, NoisyBatchNorm2d):
                    module.exclude_noise()
            return
        def reset(model, rand_init):
            for name, module in model.named_modules():
                if isinstance(module, NoisyBatchNorm2d):
                    module.reset(rand_init=rand_init, eps=eps)
                if isinstance(module, NoisyBatchNorm2d):
                    module.reset(rand_init=rand_init, eps=eps)
            return
        
        model.train()
        total_correct = 0
        total_loss = 0.0
        for i, (images, labels) in enumerate(data_loader):
            images, labels = images.to(device), labels.to(device)
            
            # calculate the adversarial perturbation for neurons
            if eps > 0.0:
                reset(model, rand_init=True)
                for _ in range(steps):
                    noise_opt.zero_grad()

                    include_noise(model)
                    output_noise = model(images)

                    loss_noise = - criterion(output_noise, labels)

                    loss_noise.backward()
                    sign_grad(model)
                    noise_opt.step()
                    # clip_noise(model)


            output_noise = model(images)
            loss_rob = criterion(output_noise, labels)

            exclude_noise(model)
            optimizer.zero_grad()
            output = model(images)
            loss = criterion(output, labels) + rob_lambda*loss_rob

            pred = output.data.max(1)[1]
            total_correct += pred.eq(labels.view_as(pred)).sum()
            total_loss += loss.item()

            loss.backward()
            optimizer.step()

        loss = total_loss / len(data_loader)
        acc = float(total_correct) / len(data_loader.dataset)
        return loss, acc
    
    
    def fea_mask_gen(self, model):
        
        batch_size = self.model.model_configuration['batch_size']
        
        x = torch.rand(batch_size, 3, 32, 32).to(self.device)

        fea_shape = model.from_input_to_features(x, 0)
        rand_mask = torch.empty_like(fea_shape[0]).uniform_(0, 1).to(self.device)
        mask = torch.nn.Parameter(rand_mask.clone().detach().requires_grad_(True))
        
        return mask


    def from_input_to_features(self, x):
        return self.latent_classifier(x)
    
    
    def from_features_to_output(self, x):
        try: y = self.torch_model.model.fl2(x.view(len(x), -1))
        except Exception as e:
            # print(e)
            y = self.torch_model.model.fc2(x.view(len(x), -1))
        return y
    
    
    def gene_mask(self, model, criterion):
        
        # ===========================
        # Load settings from configuration
        mask_lr = 0.01 # self.configuration['mask_lr']
        mepoch = 20
        
        data_loader = torch.utils.data.DataLoader(self.torch_model.data.test, batch_size=self.batch_size, shuffle=False)
        # ===========================
        
        model.train()
        fea_mask = self.fea_mask_gen(model)
        opt_mask = torch.optim.Adam([fea_mask], lr=mask_lr)

        for m in range(mepoch):
            start = time.time()
            total_mask_value = 0
            total_positive_loss = 0
            total_negative_loss = 0
            for batch_idx, (images, labels) in enumerate(data_loader):
                images, labels = images.to(self.device), labels.to(self.device)

                opt_mask.zero_grad()

                features = self.from_input_to_features(images, 0)

                pred_positive = self.from_features_to_output(fea_mask*features, 0)
                pred_negative = self.from_features_to_output((1-fea_mask)*features, 0)
                mask_norm = torch.norm(fea_mask, 1)

                loss_positive = criterion(pred_positive, labels)
                loss_negative = criterion(pred_negative, labels) 
                loss = loss_positive - loss_negative + 0.25*mask_norm/mask_norm.item()
                
                total_mask_value += mask_norm.item()
                total_positive_loss += loss_positive.item()
                total_negative_loss += loss_negative.item()

                fea_mask.data = torch.clamp(fea_mask.data, min=0, max=1)

                loss.backward()
                opt_mask.step()

            l_pos = total_positive_loss/(batch_idx+1)
            l_neg = total_negative_loss/(batch_idx+1)
            end = time.time()
            print('mask epoch: {:d}'.format(m),
                '\tmask_norm: {:.4f}'.format(total_mask_value/(batch_idx+1)), 
                '\tloss_positive:  {:.4f}'.format(l_pos),
                '\tloss_negative:  {:.4f}'.format(l_neg),
                '\ttime:  {:.4f}'.format(end - start))

        return fea_mask.data


    def test(self, model, criterion):
        
        # ===========================
        # Load settings from configuration
        
        data_loader = torch.utils.data.DataLoader(self.torch_model.data.test, batch_size=self.batch_size, shuffle=False)
        
        # ===========================
        
        model.eval()
        total_correct = 0
        total_loss = 0.0
        with torch.no_grad():
            for i, (images, labels) in enumerate(data_loader):
                images, labels = images.to(self.device), labels.to(self.device)
                output = model(images)
                total_loss += criterion(output, labels).item()
                pred = output.data.max(1)[1]
                total_correct += pred.eq(labels.data.view_as(pred)).sum()
        loss = total_loss / len(data_loader)
        acc = float(total_correct) / len(data_loader.dataset)
        
        return loss, acc


    def mask_test(self, model, criterion, data_loader, mask):
        
        # ===========================
        # Load settings from configuration
        mask = self.mask
        data_loader = torch.utils.data.DataLoader(self.torch_model.data.test, batch_size=self.batch_size, shuffle=False)
        # ===========================
        
        model.eval()
        total_correct = 0
        total_loss = 0.0
        reg = np.zeros([self.torch_model.data.num_classes])
        with torch.no_grad():
            for i, (images, labels) in enumerate(data_loader):
                images, labels = images.to(self.device), labels.to(self.device)

                features = self.from_input_to_features(images, 0)
                output = self.from_features_to_output(mask*features, 0)

                total_loss += criterion(output, labels).item()
                pred = output.data.max(1)[1]
                total_correct += pred.eq(labels.data.view_as(pred)).sum()

                for i in range(images.shape[0]):
                    p = pred[i]
                    reg[p] += 1

        loss = total_loss / len(data_loader)
        acc = float(total_correct) / len(data_loader.dataset)
        print('Prediction distribution: ', reg)
        print('Prediction targets to: ', np.argmax(reg))
        return loss, acc
    
    
    def __optimize_noisy_model(self, torch_model: Torch_Model) -> Torch_Model:
        
        # ===========================
        # Load settings from configuration
        # ===========================
        noise_epsilon = self.configuration['epsilon']
        
        trainloader = torch.utils.data.DataLoader(self.torch_model.data.test, batch_size=self.batch_size, shuffle=False)
        # ---------------------------
        
        new_model = Torch_Model(self.torch_model.data, self.torch_model.model_configuration, path=self.torch_model.path)
        new_model.model.load_state_dict(torch_model.model.state_dict())
        
        # initialize a list of small noise to the weights
        for name, param in new_model.model.named_parameters():
            if 'weight' in name:
                noise = noise_epsilon * torch.randn_like(param.data)
                param.data.add_(noise)
            
        # optimize the noise to maximize the clean loss on clean dataloader smaples
        new_model.model.train()
        for i in range(20):
            print(f'\rOptimizing weight noise, [{i:4d}/20]', end='')
            
            for batch_idx, (inputs, targets) in enumerate(trainloader):
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                new_model.optimizer.zero_grad()
                outputs = new_model.model(inputs)
                loss = new_model.loss_function(outputs, targets)
                loss.backward()
                new_model.optimizer.step()
            
            # parameters of the new model are within the noise epsilon ball of the original model
            for name, param in new_model.model.named_parameters():
                if 'weight' in name:
                    original_values = self.torch_model.model.state_dict()[name]
                    perturbation_norms = param.data/original_values
                    perturbation_norms = torch.clamp(perturbation_norms, 1-noise_epsilon, 1+noise_epsilon)
                    param.data = original_values * perturbation_norms
                    # values_min = original_values - noise_epsilon*torch.abs(original_values)
                    # values_max = original_values + noise_epsilon*torch.abs(original_values)
                    # param.data = torch.clamp(param.data, values_min, values_max)
        print()
        new_model.model.eval()
        
        return new_model
    
    
    def __get_feature_mask(self):
        
        # ===========================
        # Load settings from configuration
        # ===========================
        epochs = 400 # self.configuration['epochs']
        lambda_1 = self.configuration['mask_lambda']
        
        device = self.device
        cln_trainloader = torch.utils.data.DataLoader(self.torch_model.data.test, batch_size=self.batch_size, shuffle=False)
        
        mse = torch.nn.MSELoss()
        ce = torch.nn.CrossEntropyLoss()
        # -----------------------------
        
        tmp_img = torch.ones([1, self.num_channels] + list(self.preferred_size), device=self.device) # tmp_img = torch.ones([1, 3, self.preferred_size, self.preferred_size], device=device)
        tmp_feat = self.from_input_to_features(tmp_img).detach() # tmp_feat = classifier.from_input_to_features(tmp_img).detach()
        feat_shape = tmp_feat.shape
        init_mask = torch.randn(feat_shape).to(device)
        
        m_gen = MaskGenerator(init_mask=init_mask)# , classifier=classifier)
        opt_m = torch.optim.Adam([m_gen.mask_tanh], lr=0.01)
        
        mask_norm, str_ = 0, ''
        for m in range(epochs):
            m_gen.train()
            self.latent_classifier.train()
            for batch_idx, (cln_img, targets) in enumerate(cln_trainloader):
                print('\r', ' ' * len(str_), end='')
                str_ = f'Decoupling Benign Features, '
                str_ += f'epoch: [{m:4d}/{epochs}], loss_norm: {mask_norm:.4f}'
                print(f'\r{str_}', end='')
                
                opt_m.zero_grad()
                cln_img = cln_img.to(device)
                targets = targets.to(device)
                feat_mask = m_gen.get_raw_mask()
                cln_feat = self.from_input_to_features(cln_img) # cln_feat = classifier.from_input_to_features(cln_img)
                mask_pos_pred = self.from_features_to_output(feat_mask*cln_feat) # mask_pos_pred = classifier.from_features_to_output(feat_mask*cln_feat)
                remask_neg_pred = self.from_features_to_output((1-feat_mask)*cln_feat) # remask_neg_pred = classifier.from_features_to_output((1-feat_mask)*cln_feat)
                mask_norm = torch.norm(feat_mask, 1)

                loss_pos_pred = ce(mask_pos_pred, targets)
                loss_neg_pred = ce(remask_neg_pred, targets)            
                loss = loss_pos_pred - loss_neg_pred + lambda_1 * mask_norm
                
                loss.backward()
                opt_m.step()
        print()
        
        feat_mask = m_gen.get_raw_mask().detach()
        
        return feat_mask
    
    
    