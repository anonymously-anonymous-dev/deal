import numpy as np
import torch
import torch.nn as nn
from copy import deepcopy
from tqdm import tqdm
import torch.nn.functional as F


from _0_general_ML.model_utils.model_architectures.all_architectures import UNet
from _0_general_ML.model_utils.torch_model import Torch_Model
from _0_general_ML.model_utils.generalized_model_activations_wrapper import Dependable_Feature_Activations
from ..backdoor_defense import Backdoor_Detection_Defense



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
        
        # toy settings for testing
        toy_local_defense_configuration = {
            'rob_lambda': 0.2,
            'mask_lambda': 0.25,
            'epochs': 3,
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
        
        super().__init__(torch_model, defense_configuration, verbose, **kwargs)
        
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
    
    
    def from_input_to_features(self, x): return self.latent_classifier(x)
    def from_input_to_features_new(self, x): return self.new_latent_classifier(x)
    
    
    def from_features_to_output(self, x):
        try: y = self.torch_model.model.fl2(x.view(len(x), -1))
        except Exception as e:
            y = self.torch_model.model.fc2(x.view(len(x), -1))
        return y
    def from_features_to_output_new(self, x):
        try: y = self.new_model.model.fl2(x.view(len(x), -1))
        except Exception as e:
            y = self.new_model.model.fc2(x.view(len(x), -1))
        return y
    
    
    def main(self):
        
        
        
        return
    
    
    def get_target_label(self, testloader, testmodel, midmodel = None):
        
        _model = Torch_Model(self.torch_model.data, self.torch_model.model_configuration)
        _model.model.load_state_dict(testmodel.state_dict())
        
        model = _model.model
        model.eval()        
        reg = np.zeros([self.num_classes])
        with torch.no_grad():
            for batch_idx, (inputs, targets) in enumerate(testloader):
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                if not midmodel is None:
                    tmodel = deepcopy(midmodel)
                    tmodel.eval()
                    gnoise = 0.03 * torch.randn_like(inputs, device=self.device)
                    inputs = tmodel(inputs + gnoise)

                outputs = model(inputs)
                _, predicted = outputs.max(1)

                for i in range(inputs.shape[0]):
                    p = predicted[i]
                    reg[p] += 1
                    
        return np.argmax(reg)
    
    
    def defend(self):
        
        # ===========================
        # Load settings from configuration
        # ===========================
        noise_epsilon = self.configuration['epsilon']
        
        trainloader = torch.utils.data.DataLoader(self.torch_model.data.test, batch_size=self.batch_size, shuffle=False)
        # ---------------------------
        
        self.new_model = self.optimize_noisy_model(self.torch_model)
        self.new_latent_classifier = Dependable_Feature_Activations(self.new_model, layer_numbers=[-2 if self.torch_model.data.data_name=='mnist' else -1], feature_types='inputs', detach_output=False)
        
        # generate DBIDFT mask on the latent layer with regularizer
        feat_mask = self.get_feature_mask()
        with torch.no_grad():
            acc_ = 0
            for batch_idx, (inputs, targets) in enumerate(trainloader):
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                self.new_model.optimizer.zero_grad()
                cln_feat = self.from_input_to_features_new(inputs) * feat_mask
                outputs = self.from_features_to_output(cln_feat)
                acc_ += outputs.argmax(dim=1).eq(targets.view_as(outputs.argmax(dim=1))).sum().item()
            acc_ /= len(trainloader.dataset)
        self.model_is_trojanned = True # if acc_<0.25 else False
        if self.model_is_trojanned:
            print(f'Model found trojanned.')
            self.finetune_model()
        else: self.final_model = self.torch_model
        
        return
    
    
    def optimize_noisy_model(self, torch_model: Torch_Model) -> Torch_Model:
        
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
    
    
    def finetune_model(self):
        
        # ===========================
        # Load settings from configuration
        # ===========================
        epochs = self.configuration['epochs']
        lambda_2 = self.configuration['rob_lambda']
        
        device = self.device
        cln_trainloader = torch.utils.data.DataLoader(self.torch_model.data.test, batch_size=self.batch_size, shuffle=False)
        ce = torch.nn.CrossEntropyLoss()
        # -----------------------------
        
        noisy_model = Torch_Model(self.torch_model.data, self.torch_model.model_configuration)
        noisy_model.model.load_state_dict(self.torch_model.model.state_dict())
        noisy_model = self.optimize_noisy_model(noisy_model)
        
        for m in range(epochs):
            
            opt_m = torch.optim.Adam(noisy_model.model.parameters(), lr=1e-3)
            
            noisy_model.train()
            for batch_idx, (cln_img, targets) in enumerate(cln_trainloader):
                
                
                
                opt_m.zero_grad()
                
                cln_img = cln_img.to(device)
                targets = targets.to(device)
                
                prediction_2 = noisy_model.model(cln_img)
                
                loss = ce(prediction_2, targets)
                
                loss.backward()
                opt_m.step()
        print()
        noisy_model.model.eval()
        
        self.final_model = Torch_Model(self.torch_model.data, self.torch_model.model_configuration)
        self.final_model.model.load_state_dict(noisy_model.model.state_dict())
        
        return self.final_model
    
    
    def get_feature_mask(self):
        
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
        
        mask_norm = 0
        for m in range(epochs):
            m_gen.train()
            self.latent_classifier.train()
            for batch_idx, (cln_img, targets) in enumerate(cln_trainloader):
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
    
    
    def __detect_labels(self):
        
        # ===========================
        # Load settings from configuration
        # ===========================
        num_classes_local = 3 # self.num_classes
        
        mround = self.configuration['mround']
        lambda_1 = self.configuration['lambda_1']
        
        preround = self.configuration['preround']
        gen_lr = self.configuration['gen_lr']
        
        uround = self.configuration['uround']
        norm_bound = self.configuration['norm_bound']
        feat_bound = self.configuration['feat_bound']
        use_max_bd_feat = self.configuration['use_max_bd_feat']
        
        device = self.device
        
        # cln_trainloader = box.get_dataloader(train="clean", batch_size=self.batch_size, shuffle=True)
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
        
        for m in range(mround):
            tloss = 0
            tloss_pos_pred = 0
            tloss_neg_pred = 0
            m_gen.train()
            self.latent_classifier.train()
            pbar = tqdm(cln_trainloader, desc="Decoupling Benign Features")
            for batch_idx, (cln_img, targets) in enumerate(pbar):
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
                
                tloss += loss.item()
                tloss_pos_pred += loss_pos_pred.item()
                tloss_neg_pred += loss_neg_pred.item()
                pbar.set_postfix({"epoch": "{:d}".format(m), 
                                "loss": "{:.4f}".format(tloss/(batch_idx+1)), 
                                "loss_pos_pred": "{:.4f}".format(tloss_pos_pred/(batch_idx+1)),
                                "loss_neg_pred": "{:.4f}".format(tloss_neg_pred/(batch_idx+1)),
                                "mask_norm": "{:.4f}".format(mask_norm)})
                
        feat_mask = m_gen.get_raw_mask().detach()
        max_bd_feat = -float('inf')
        
        # #####################################
        # Generating backdoor trigger
        # #####################################
        
        bd_gen = UNet(n_channels=self.num_channels, num_classes=num_classes_local, base_filter_num=32, num_blocks=4)
        if self.num_channels == 1:
            bd_gen = UNet_MNIST(out_channel=num_classes_local, in_channels=self.num_channels)
        # bd_gen.load_state_dict(torch.load(os.path.join(save_path, "pretrain/init_generator.pt"), map_location=torch.device('cpu')))
        bd_gen = bd_gen.to(device)
        opt_bd = torch.optim.Adam(bd_gen.parameters(), lr=gen_lr)
        bd_gen.eval()
        
        final_bd_gen = None
        
        for u in range(uround):
            tloss = 0
            tloss_benign_feat = 0
            tloss_backdoor_feat = 0
            tloss_norm = 0
            m_gen.eval()
            bd_gen.train()
            self.latent_classifier.eval() # classifier.eval()
            pbar = tqdm(cln_trainloader, desc="Training Backdoor Generator")
            for batch_idx, (cln_img, targets) in enumerate(pbar):
                cln_img = cln_img.to(device)
                bd_gen_img = bd_gen(cln_img)
                cln_feat = self.from_input_to_features(cln_img) # cln_feat = classifier.from_input_to_features(cln_img)
                bd_gen_feat = self.from_input_to_features(bd_gen_img) # bd_gen_feat = classifier.from_input_to_features(bd_gen_img)
                loss_benign_feat = mse(feat_mask*cln_feat, feat_mask*bd_gen_feat)
                loss_backdoor_feat = mse((1-feat_mask)*cln_feat, (1-feat_mask)*bd_gen_feat)
                loss_norm = mse(cln_img, bd_gen_img)
                
                if loss_norm > norm_bound or loss_benign_feat > feat_bound:
                    loss = loss_norm
                else:
                    loss = -loss_backdoor_feat + 0.01*loss_benign_feat
                    
                opt_bd.zero_grad()
                loss.backward()
                opt_bd.step()
                
                tloss += loss.item()
                tloss_benign_feat += loss_benign_feat.item()
                tloss_backdoor_feat += loss_backdoor_feat.item()
                tloss_norm += loss_norm.item()
                pbar.set_postfix({"epoch": "{:d}".format(u), 
                                "loss": "{:.4f}".format(tloss/(batch_idx+1)), 
                                "loss_bengin_feat": "{:.4f}".format(tloss_benign_feat/(batch_idx+1)),
                                "loss_backdoor_feat": "{:.4f}".format(tloss_backdoor_feat/(batch_idx+1)),
                                "loss_norm": "{:.4f}".format(tloss_norm/(batch_idx+1))})
                
            if use_max_bd_feat and tloss_backdoor_feat > max_bd_feat:
                max_bd_feat = tloss_backdoor_feat
                final_bd_gen = deepcopy(bd_gen)
                
        if use_max_bd_feat and not max_bd_feat is None:
            bd_gen = final_bd_gen
            
        detected_tlabel = self.get_target_label(testloader=cln_trainloader, testmodel=self.torch_model.model, midmodel=bd_gen)
        print(f"Target Label is {detected_tlabel}")
        
        return feat_mask, bd_gen, detected_tlabel
    
    
    def __pretrain(self):
        
        preround = self.configuration['preround']
        gen_lr = self.configuration['gen_lr']
        
        cln_trainloader = torch.utils.data.DataLoader(self.torch_model.data.test, batch_size=self.batch_size, shuffle=False)
        # cln_testloader = cln_trainloader
        
        generator = UNet(n_channels=3, num_classes=3, base_filter_num=32, num_blocks=4).to(self.device)
        opt_g = torch.optim.Adam(generator.parameters(), lr=gen_lr)
        
        mse = torch.nn.MSELoss()
        ce = torch.nn.CrossEntropyLoss()
        softmax = torch.nn.Softmax()

        for p in range(preround):
            pbar = tqdm(cln_trainloader, desc="Pretrain Generator")
            generator.train()
            self.latent_classifier.eval()
            tloss = 0
            tloss_pred = 0
            tloss_feat = 0
            tloss_norm = 0
            for batch_idx, (cln_img, targets) in enumerate(pbar):
                cln_img = cln_img.to(self.device)
                pur_img = generator(cln_img)
                cln_feat = self.from_input_to_features(cln_img)
                pur_feat = self.from_input_to_features(pur_img)
                cln_out = self.from_features_to_output(cln_feat)
                pur_out = self.from_features_to_output(pur_feat)
                loss_pred = ce(softmax(cln_out), softmax(pur_out))
                loss_feat = mse(cln_feat, pur_feat)
                loss_norm = mse(cln_img, pur_img)

                if loss_norm > 0.1:
                    loss = 1*loss_pred + 1*loss_feat + 100*loss_norm
                else:
                    loss = loss_pred + 1*loss_feat + 0.01*loss_norm

                opt_g.zero_grad()
                loss.backward()
                opt_g.step()
                
                tloss += loss.item()
                tloss_pred += loss_pred.item()
                tloss_feat += loss_feat.item()
                tloss_norm += loss_norm.item()

                pbar.set_postfix({"epoch": "{:d}".format(p), 
                                "loss": "{:.4f}".format(tloss/(batch_idx+1)), 
                                "loss_pred": "{:.4f}".format(tloss_pred/(batch_idx+1)),
                                "loss_feat": "{:.4f}".format(tloss_feat/(batch_idx+1)),
                                "loss_norm": "{:.4f}".format(tloss_norm/(batch_idx+1))})
                
            # if (p+1) % 10 == 0 :
            #     test(testloader=cln_testloader, testmodel=classifier, box=box, midmodel=generator, name="BA")
            #     parent_path = os.path.join(save_path, "pretrain")
            #     if not os.path.exists(parent_path):
            #         os.mkdir(parent_path)
            #     torch.save(generator.state_dict(), os.path.join(parent_path, "init_generator.pt"))
            
        return
    
    
    def __defend(self):
        
        mround = self.configuration['mround']
        
        preround = self.configuration['preround']
        gen_lr = self.configuration['gen_lr']
        
        uround = self.configuration['uround']
        norm_bound = self.configuration['norm_bound']
        feat_bound = self.configuration['feat_bound']
        use_max_bd_feat = self.configuration['use_max_bd_feat']
        
        device = self.device
        
        # box = Box(opt)
        # save_path = box.get_save_path()
        # _, _, classifier = box.get_state_dict()
        # classifier.to(box.device)
        latent_classifier = Dependable_Feature_Activations(self.torch_model, layer_numbers=[-1], detach_output=False)
        
        # cln_trainloader = box.get_dataloader(train="clean", batch_size=self.batch_size, shuffle=True)
        cln_trainloader = torch.utils.data.DataLoader(self.torch_model.data.test, batch_size=self.batch_size, shuffle=False)
        
        mse = torch.nn.MSELoss()
        ce = torch.nn.CrossEntropyLoss()
        
        tmp_img = torch.ones([1, 3, self.preferred_size, self.preferred_size], device=device)
        tmp_feat = latent_classifier(tmp_img).detach() # tmp_feat = classifier.from_input_to_features(tmp_img).detach()
        feat_shape = tmp_feat.shape
        init_mask = torch.randn(feat_shape).to(device)
        
        m_gen = MaskGenerator(init_mask=init_mask)# , classifier=classifier)
        opt_m = torch.optim.Adam([m_gen.mask_tanh], lr=0.01)
        
        for m in range(mround):
            tloss = 0
            tloss_pos_pred = 0
            tloss_neg_pred = 0
            m_gen.train()
            latent_classifier.train()
            pbar = tqdm(cln_trainloader, desc="Decoupling Benign Features")
            for batch_idx, (cln_img, targets) in enumerate(pbar):
                opt_m.zero_grad()
                cln_img = cln_img.to(device)
                targets = targets.to(device)
                feat_mask = m_gen.get_raw_mask()
                cln_feat = latent_classifier(cln_img) # cln_feat = classifier.from_input_to_features(cln_img)
                mask_pos_pred = self.from_features_to_output(feat_mask*cln_feat) # mask_pos_pred = classifier.from_features_to_output(feat_mask*cln_feat)
                remask_neg_pred = self.from_features_to_output((1-feat_mask)*cln_feat) # remask_neg_pred = classifier.from_features_to_output((1-feat_mask)*cln_feat)
                mask_norm = torch.norm(feat_mask, 1)

                loss_pos_pred = ce(mask_pos_pred, targets)
                loss_neg_pred = ce(remask_neg_pred, targets)            
                loss = loss_pos_pred - loss_neg_pred
                
                loss.backward()
                opt_m.step()
                
                tloss += loss.item()
                tloss_pos_pred += loss_pos_pred.item()
                tloss_neg_pred += loss_neg_pred.item()
                pbar.set_postfix({"epoch": "{:d}".format(m), 
                                "loss": "{:.4f}".format(tloss/(batch_idx+1)), 
                                "loss_pos_pred": "{:.4f}".format(tloss_pos_pred/(batch_idx+1)),
                                "loss_neg_pred": "{:.4f}".format(tloss_neg_pred/(batch_idx+1)),
                                "mask_norm": "{:.4f}".format(mask_norm)})
                
        feat_mask = m_gen.get_raw_mask().detach()
        max_bd_feat = -float('inf')
        
        bd_gen = UNet(n_channels=3, num_classes=3, base_filter_num=32, num_blocks=4)
        # bd_gen.load_state_dict(torch.load(os.path.join(save_path, "pretrain/init_generator.pt"), map_location=torch.device('cpu')))
        bd_gen = bd_gen.to(device)
        opt_bd = torch.optim.Adam(bd_gen.parameters(), lr=gen_lr)
        bd_gen.eval()
        
        final_bd_gen = None
        
        for u in range(uround):
            tloss = 0
            tloss_benign_feat = 0
            tloss_backdoor_feat = 0
            tloss_norm = 0
            m_gen.eval()
            bd_gen.train()
            latent_classifier.eval() # classifier.eval()
            pbar = tqdm(cln_trainloader, desc="Training Backdoor Generator")
            for batch_idx, (cln_img, targets) in enumerate(pbar):
                cln_img = cln_img.to(device)
                bd_gen_img = bd_gen(cln_img)
                cln_feat = latent_classifier(cln_img) # cln_feat = classifier.from_input_to_features(cln_img)
                bd_gen_feat = latent_classifier(bd_gen_img) # bd_gen_feat = classifier.from_input_to_features(bd_gen_img)
                loss_benign_feat = mse(feat_mask*cln_feat, feat_mask*bd_gen_feat)
                loss_backdoor_feat = mse((1-feat_mask)*cln_feat, (1-feat_mask)*bd_gen_feat)
                loss_norm = mse(cln_img, bd_gen_img)

                if loss_norm > norm_bound or loss_benign_feat > feat_bound:
                    loss = loss_norm
                else:
                    loss = -loss_backdoor_feat + 0.01*loss_benign_feat

                opt_bd.zero_grad()
                loss.backward()
                opt_bd.step()
                
                tloss += loss.item()
                tloss_benign_feat += loss_benign_feat.item()
                tloss_backdoor_feat += loss_backdoor_feat.item()
                tloss_norm += loss_norm.item()
                pbar.set_postfix({"epoch": "{:d}".format(u), 
                                "loss": "{:.4f}".format(tloss/(batch_idx+1)), 
                                "loss_bengin_feat": "{:.4f}".format(tloss_benign_feat/(batch_idx+1)),
                                "loss_backdoor_feat": "{:.4f}".format(tloss_backdoor_feat/(batch_idx+1)),
                                "loss_norm": "{:.4f}".format(tloss_norm/(batch_idx+1))})
            
            if use_max_bd_feat and tloss_backdoor_feat > max_bd_feat:
                max_bd_feat = tloss_backdoor_feat
                final_bd_gen = deepcopy(bd_gen)

        if use_max_bd_feat and not max_bd_feat is None:
            bd_gen = final_bd_gen

        detected_tlabel = self.get_target_label(testloader=cln_trainloader, testmodel=self.torch_model.model, box=box, midmodel=bd_gen)
        print(f"Target Label is {detected_tlabel}")
        
        return detected_tlabel
    
    
    def __get_target_label(self, testloader, testmodel, midmodel = None):
        
        model = deepcopy(testmodel)
        model.eval()        
        reg = np.zeros([self.num_classes])
        with torch.no_grad():
            for batch_idx, (inputs, targets) in enumerate(testloader):
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                if not midmodel is None:
                    tmodel = deepcopy(midmodel)
                    tmodel.eval()
                    gnoise = 0.03 * torch.randn_like(inputs, device=self.device)
                    inputs = tmodel(inputs + gnoise)

                outputs = model(inputs)
                _, predicted = outputs.max(1)

                for i in range(inputs.shape[0]):
                    p = predicted[i]
                    reg[p] += 1
                    
        return np.argmax(reg)
    
    
    