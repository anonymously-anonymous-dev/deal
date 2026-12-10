import numpy as np
import torch
import random
import torch.nn as nn
from copy import deepcopy
from tqdm import tqdm
import torch.nn.functional as F


from _0_general_ML.data_utils.torch_dataset import Torch_Dataset
from _0_general_ML.data_utils.torch_subdataset import Client_SubDataset, Limited_Dataset, Limited_Dataset_Efficient
from _0_general_ML.model_utils.model_architectures.all_architectures import UNet
from _0_general_ML.model_utils.torch_model import Torch_Model
from _0_general_ML.model_utils.generalized_model_activations_wrapper import Dependable_Feature_Activations
from .backdoor_defense import Backdoor_Detection_Defense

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

    def __init__(self, out_channel, in_channels: int=3, preferred_size: int=32, input_size: int=28):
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
        self.resize_32 = nn.Upsample(size=(preferred_size, preferred_size), mode='bilinear', align_corners=True)
        self.resize_28 = nn.Upsample(size=(input_size, input_size), mode='bilinear', align_corners=True)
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
    
    

class BTIDBF(Backdoor_Detection_Defense):
    
    def __init__(self, torch_model = None, defense_configuration = {}, verbose = False, **kwargs):
        
        self.original_data_never_to_be_used_and_just_to_save = deepcopy(torch_model.data)
        
        assert isinstance(torch_model, Torch_Model), f'Torch model should be instance of the class Torch_Model.'
        size_data = min(torch_model.data.train.__len__(), torch_model.data.test.__len__())
        size_data = min(50, size_data)
        size_data = 20 if (size_data * torch_model.data.num_classes) > 1000 else size_data
        limited_data = Limited_Dataset_Efficient(torch_model.data, size=size_data)
        torch_model.data = limited_data
        
        # toy configuration for testing
        toy_local_defense_configuration = {
            'mround': 3,
            
            'preround': 3,
            'gen_lr': 1e-3,
            'base_filter_num': 32,
            
            'uround': 3,
            'norm_bound': 0.3,
            'feat_bound': 3,
            'use_max_bd_feat': False,
            
            'nround': 2,
            'pur_round': 2,
            'pur_norm_bound': 0.05,
            'earlystop': False,
        }
        local_defense_configuration = deepcopy(toy_local_defense_configuration)
        
        default_local_defense_configuration = {
            'mround': 20,
            
            'preround': 50,
            'gen_lr': 1e-3,
            'base_filter_num': 32,
            
            'uround': 30,
            'norm_bound': 0.3,
            'feat_bound': 3,
            'use_max_bd_feat': False,
            'reverse_lr': 0.01,
            
            'nround': 5,
            'pur_round': 30,
            'pur_norm_bound': 0.05,
            'earlystop': False,
        }
        local_defense_configuration = deepcopy(default_local_defense_configuration)
        for key in local_defense_configuration.keys():
            if key not in defense_configuration.keys():
                defense_configuration[key] = local_defense_configuration[key]
        
        super().__init__(torch_model=torch_model, defense_configuration=defense_configuration, verbose=verbose, **kwargs)
        
        return
    
    
    def configure_defense(self, *args, defense_configuration = ..., **kwargs):
        
        super().configure_defense(*args, defense_configuration=defense_configuration, **kwargs)
        
        self.latent_classifier = Dependable_Feature_Activations(self.torch_model, layer_numbers=[-2 if self.torch_model.data.data_name=='mnist' else -1], feature_types='inputs', detach_output=False)
        self.preferred_size = self.torch_model.data.preferred_size
        self.batch_size = min(256, self.torch_model.model_configuration['batch_size'])
        self.device = self.torch_model.device
        self.num_channels = self.torch_model.data.channels
        self.num_classes = self.torch_model.data.num_classes
        
        self.generator = self.pretrain()
        
        return
    
    
    def from_input_to_features(self, x):
        return self.latent_classifier(x)
    
    
    def from_features_to_output(self, x):
            try: y = self.torch_model.model.fc(x.view(len(x), -1))
            except Exception as e:
                # print(f"Error in from_features_to_output: {e}")
                y = self.torch_model.model.backbone.fc(x.view(len(x), -1))
            return y
        
    
    def get_target_label(self, testloader, testmodel, midmodel = None) -> int:
        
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
                predicted = torch.clamp(predicted, min=0, max=self.num_classes-1)

                for i in range(inputs.shape[0]):
                    p = predicted[i]
                    reg[p] += 1
                    
        return np.argmax(reg)
    
    
    def pretrain(self):
        
        # ===========================
        # Loading/Setting variables from configurations
        # ===========================
        preround = self.configuration['preround']
        gen_lr = self.configuration['gen_lr']
        
        num_classes_local = 3 # self.num_classes
        cln_trainloader = torch.utils.data.DataLoader(self.torch_model.data.test, batch_size=self.batch_size, shuffle=False)
        # cln_testloader = cln_trainloader
        # ----------------------------
        
        generator = UNet(n_channels=self.num_channels, num_classes=num_classes_local, base_filter_num=self.configuration['base_filter_num'], num_blocks=4).to(self.device)
        if self.num_channels == 1:
            generator = UNet_MNIST(out_channel=num_classes_local, in_channels=self.num_channels).to(self.device)
        opt_g = torch.optim.Adam(generator.parameters(), lr=gen_lr)
        
        mse = torch.nn.MSELoss()
        ce = torch.nn.CrossEntropyLoss()
        softmax = torch.nn.Softmax()
        
        for p in range(preround):
            generator.train()
            self.latent_classifier.eval()
            tloss = 0
            tloss_pred = 0
            tloss_feat = 0
            tloss_norm = 0
            for batch_idx, (cln_img, targets) in enumerate(cln_trainloader):
                str_ = f'Pretraining Generator, '
                str_ += f'epoch: {p:d}, loss: {tloss/(batch_idx+1):.4f}, loss_pred: {tloss_pred/(batch_idx+1):.4f}, loss_feat: {tloss_feat/(batch_idx+1):.4f}'
                str_ += f', loss_norm: {tloss_norm/(batch_idx+1):.4f}'
                print(f'\r{str_}', end='')
                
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
                
            # if (p+1) % 10 == 0 :
            #     test(testloader=cln_testloader, testmodel=classifier, box=box, midmodel=generator, name="BA")
            #     parent_path = os.path.join(save_path, "pretrain")
            #     if not os.path.exists(parent_path):
            #         os.mkdir(parent_path)
            #     torch.save(generator.state_dict(), os.path.join(parent_path, "init_generator.pt"))
        print()
        
        generator.to('cpu')
            
        return generator
    
    
    def reverse(
        self, 
        model, pur_gen, bd_gen, 
        opt_bd: torch.optim.Adam,
        n: int=0, detected_tlabel: int=0,
    ):
        
        # ================
        # Loading some variables
        # =================
        mround = self.configuration['mround']
        uround = self.configuration['uround']
        norm_bound = self.configuration['norm_bound']
        feat_bound = self.configuration['feat_bound']
        reverse_lr = self.configuration.get('reverse_lr', 0.01)
        # -----------------
        
        # =================
        # Setting variables
        # =================
        device = self.device
        cln_trainloader = torch.utils.data.DataLoader(self.torch_model.data.test, batch_size=self.batch_size)
        mask_norm = 0
        
        _inv_classifier = Torch_Model(self.torch_model.data, self.torch_model.model_configuration)
        _inv_classifier.model.load_state_dict(model.state_dict())
        inv_classifier = _inv_classifier.model
        
        mse = torch.nn.MSELoss()
        ce = torch.nn.CrossEntropyLoss()
        softmax = torch.nn.Softmax()
        # -----------------
        
        inv_classifier.eval()
        tmp_img = torch.ones([1, self.num_channels] + list(self.preferred_size), device=self.device)
        tmp_feat = self.from_input_to_features(tmp_img)
        feat_shape = tmp_feat.shape
        init_mask = torch.randn(feat_shape).to(device)
        m_gen = MaskGenerator(init_mask=init_mask)
        opt_m = torch.optim.Adam([m_gen.mask_tanh], lr=reverse_lr)
        for m in range(mround):
            tloss = 0
            tloss_pos_pred = 0
            tloss_neg_pred = 0
            m_gen.train()
            inv_classifier.eval() #.train()
            for batch_idx, (cln_img, targets) in enumerate(cln_trainloader):
                str_ = f'Decoupling Benign Features, '
                str_ += f'round: {n:d}, epoch: {m:d}, loss: {tloss/(batch_idx+1):.4f}, loss_pos_pred: {tloss_pos_pred/(batch_idx+1):.4f}'
                str_ += f', loss_neg_pred: {tloss_neg_pred/(batch_idx+1):.4f}, loss_norm: {mask_norm:.4f}'
                print(f'\r{str_}', end='')
                
                opt_m.zero_grad()
                cln_img = cln_img.to(device)
                targets = targets.to(device)
                feat_mask = m_gen.get_raw_mask()
                cln_feat = self.from_input_to_features(cln_img)
                mask_pos_pred = self.from_features_to_output(feat_mask*cln_feat)
                remask_neg_pred = self.from_features_to_output((1-feat_mask)*cln_feat)
                mask_norm = torch.norm(feat_mask, 1)

                loss_pos_pred = ce(mask_pos_pred, targets)
                loss_neg_pred = ce(remask_neg_pred, targets)            
                loss = loss_pos_pred - loss_neg_pred

                loss.backward()
                opt_m.step()

                tloss += loss.item()
                tloss_pos_pred += loss_pos_pred.item()
                tloss_neg_pred += loss_neg_pred.item()
                
        feat_mask = m_gen.get_raw_mask().detach()
        for u in range(uround):
            tloss = 0
            tloss_benign_feat = 0
            tloss_backdoor_feat = 0
            tloss_norm = 0
            m_gen.eval()
            pur_gen.eval()
            bd_gen.train()
            inv_classifier.eval()
            for batch_idx, (cln_img, targets) in enumerate(cln_trainloader):
                str_ = 'Training Backdoor Generator, '
                str_ += f'round: {n:d}, epoch: {u:d}, loss: {tloss/(batch_idx+1):.4f}, loss_benign_feat: {tloss_benign_feat/(batch_idx+1):.4f}'
                str_ += f', loss_backdoor_feat: {tloss_backdoor_feat/(batch_idx+1):.4f}, loss_norm: {tloss_norm/(batch_idx+1):.4f}'
                print(f'\r{str_}', end='')
                
                cln_img = cln_img.to(device)
                
                if n>0:
                    bd_gen_img = pur_gen(bd_gen(cln_img))
                else:
                    bd_gen_img = bd_gen(cln_img)
                    
                cln_feat = self.from_input_to_features(cln_img)
                bd_gen_feat = self.from_input_to_features(bd_gen_img)
                loss_benign_feat = mse(feat_mask*cln_feat, feat_mask*bd_gen_feat)
                loss_backdoor_feat = mse((1-feat_mask)*cln_feat, (1-feat_mask)*bd_gen_feat)
                loss_norm = mse(cln_img, bd_gen_img)
                
                bd_gen_pred = inv_classifier(bd_gen_img)
                loss = - loss_backdoor_feat + 0.01 * loss_benign_feat - ce(bd_gen_pred, targets.to(device))
                
                # if loss_norm > norm_bound or loss_benign_feat > feat_bound:
                #     loss = loss_norm
                # else:
                #     loss = -loss_backdoor_feat + 0.01*loss_benign_feat

                if n > 0:
                    inv_tlabel = torch.ones_like(targets, device=device)*detected_tlabel
                    bd_gen_pred = inv_classifier(bd_gen_img)
                    loss += ce(bd_gen_pred, inv_tlabel)

                opt_bd.zero_grad()
                loss.backward()
                opt_bd.step()
                
                tloss += loss.item()
                tloss_benign_feat += loss_benign_feat.item()
                tloss_backdoor_feat += loss_backdoor_feat.item()
                tloss_norm += loss_norm.item()
        print()
                
        return
    
    
    def purify(
        self, 
        model, pur_gen, bd_gen,
        opt_pur: torch.optim.Adam,
        n: int=0
    ):
        
        # =================
        # Loading variables
        # =================
        pur_round = self.configuration['pur_round']
        pur_norm_bound = self.configuration['pur_norm_bound']
        # -----------------
        
        # =================
        # Setting common variables
        # =================
        device = self.device
        
        cln_trainloader = torch.utils.data.DataLoader(self.torch_model.data.test, batch_size=self.batch_size)
        cln_testloader = cln_trainloader
        
        _inv_classifier = Torch_Model(self.torch_model.data, self.torch_model.model_configuration)
        _inv_classifier.model.load_state_dict(model.state_dict())
        classifier = _inv_classifier.model
        
        mse = torch.nn.MSELoss()
        ce = torch.nn.CrossEntropyLoss()
        softmax = torch.nn.Softmax()
        # -----------------
        
        for p in range(pur_round):
            bd_gen.eval()
            classifier.eval()
            pur_gen.train()
            tloss = 0
            tloss_pred = 0
            tloss_feat = 0
            tloss_norm = 0
            for batch_idx, (cln_img, targets) in enumerate(cln_trainloader):
                str_ = f'Training Purification Generator, '
                str_ += f'round: {n:d}, epoch: {p:d}, loss: {tloss/(batch_idx+1):.4f}, loss_pred: {tloss_pred/(batch_idx+1):.4f}'
                str_ += f', loss_feat: {tloss_feat/(batch_idx+1):.4f}, loss_norm: {tloss_norm/(batch_idx+1):.4f}'
                print(f'\r{str_}', end='')
                
                gnoise = 0.03 * torch.randn_like(cln_img, device=device)
                cln_img, targets = cln_img.to(device), targets.to(device)
                bd_gen_num = int(0.1*cln_img.shape[0] + 1)
                bd_gen_list = random.sample(range(cln_img.shape[0]), bd_gen_num)
                bd_gen_img = deepcopy(cln_img).to(device)
                bd_gen_img[bd_gen_list] = bd_gen(bd_gen_img[bd_gen_list])
                pur_img = pur_gen(bd_gen_img + gnoise)
                
                cln_feat = self.from_input_to_features(cln_img)
                pur_feat = self.from_input_to_features(pur_img)
                pur_pred = self.from_features_to_output(pur_feat)
                loss_pred = ce(pur_pred, targets)
                loss_feat = mse(cln_feat, pur_feat)
                loss_norm = mse(cln_img, pur_img)
                
                if loss_norm > pur_norm_bound:
                    loss = loss_pred + 100*loss_norm + loss_feat
                else:
                    loss = loss_pred + loss_norm + loss_feat
                    
                tloss += loss.item()
                tloss_pred += loss_pred.item()
                tloss_feat += loss_feat.item()
                tloss_norm += loss_norm.item()
                
                opt_pur.zero_grad()
                loss.backward()
                opt_pur.step()
                            
            # if ((p+1) % 10) == 0:
            #     test(testloader=cln_testloader, testmodel=classifier, box=box, poisoned=False, midmodel=pur_gen, name="BA")
            #     test(testloader=cln_testloader, testmodel=classifier, box=box, poisoned=True, poitarget=True, midmodel=pur_gen, passlabel=box.tlabel, name="ASR")
        print()
        
        return
    
    
    def defend(self):
        
        # ======================
        # Loading variables from configurations
        # ======================
        gen_lr = self.configuration['gen_lr']
        nround = self.configuration['nround']
        earlystop = self.configuration['earlystop']
        
        num_classes_local = 3 # self.num_classes
        device = self.device
        # ----------------------
        
        # save_path = box.get_save_path()
        classifier = self.torch_model.model
        
        cln_trainloader = torch.utils.data.DataLoader(self.torch_model.data.test, batch_size=self.batch_size)
        cln_testloader = cln_trainloader
        
        bd_gen = UNet(n_channels=self.num_channels, num_classes=num_classes_local, base_filter_num=self.configuration['base_filter_num'], num_blocks=4)
        if self.num_channels == 1:
            bd_gen = UNet_MNIST(out_channel=num_classes_local, in_channels=self.num_channels).to(self.device)
        bd_gen.load_state_dict(self.generator.state_dict())
        bd_gen = bd_gen.to(device)
        opt_bd = torch.optim.Adam(bd_gen.parameters(), lr=gen_lr)
        bd_gen.eval()
        
        self.pur_gen = UNet(n_channels=self.num_channels, num_classes=num_classes_local, base_filter_num=self.configuration['base_filter_num'], num_blocks=4)
        if self.num_channels == 1:
            self.pur_gen = UNet_MNIST(out_channel=num_classes_local, in_channels=self.num_channels).to(self.device)
        self.pur_gen.load_state_dict(self.generator.state_dict())
        self.pur_gen = self.pur_gen.to(device)
        opt_pur = torch.optim.Adam(self.pur_gen.parameters(), lr=gen_lr)
        
        detected_tlabel = None
        for n in range(nround):
            self.reverse(classifier, self.pur_gen, bd_gen, opt_bd, n=n, detected_tlabel=detected_tlabel)
            if n == 0:
                detected_tlabel = self.get_target_label(testloader=cln_trainloader, testmodel=classifier, midmodel=bd_gen)
                # detected_tlabel = get_target_label(testloader=cln_trainloader, testmodel=classifier, box=box, midmodel=bd_gen)
            elif earlystop:
                checked_tlabel = self.get_target_label(testloader=cln_trainloader, testmodel=classifier, midmodel=bd_gen)
                # checked_tlabel = get_target_label(testloader=cln_trainloader, testmodel=classifier, box=box, midmodel=bd_gen)
                if checked_tlabel != detected_tlabel:
                    break
            self.purify(classifier, self.pur_gen, bd_gen, opt_pur, n=n)
            
        altered_model = Torch_Model(self.torch_model.data, self.torch_model.model_configuration, path='')
        altered_model.model.load_state_dict(self.torch_model.model.state_dict())
        altered_model.model = self.purify_model(altered_model.model)
        
        # self.final_model = deepcopy(altered_model)
        self.final_model = Torch_Model(altered_model.data, altered_model.model_configuration, path=altered_model.path)
        self.final_model.model = deepcopy(altered_model.model)
        
        return
        
    
    def purify_model(self, model: torch.nn.Module=None, **kwargs):
        
        class Purified_Net(torch.nn.Module):
            
            def __init__(local_self, net, **kwargs):
                super().__init__()
                assert net is not None, 'model is None. Please pass a model to be purified for STRIP to work.'
                local_self.net = net
                return
            
            
            def __call__(local_self, dataset):
                output = local_self.net(self.pur_gen(dataset.to(self.device)))
                return output
            
            
        return Purified_Net(model)
    
    
    def detect_or_inverse(self):
        
        num_classes_local = 3 # self.num_classes
        mround = self.configuration['mround']
        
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
        
        tmp_img = torch.ones([1, self.num_channels] + list(self.preferred_size), device=self.device) # tmp_img = torch.ones([1, 3, self.preferred_size, self.preferred_size], device=device)
        tmp_feat = self.from_input_to_features(tmp_img).detach() # tmp_feat = classifier.from_input_to_features(tmp_img).detach()
        feat_shape = tmp_feat.shape
        init_mask = torch.randn(feat_shape).to(device)
        
        m_gen = MaskGenerator(init_mask=init_mask)# , classifier=classifier)
        opt_m = torch.optim.Adam([m_gen.mask_tanh], lr=0.01)
        
        mask_norm = 0
        for m in range(mround):
            tloss = 0
            tloss_pos_pred = 0
            tloss_neg_pred = 0
            m_gen.train()
            self.latent_classifier.eval() #.train()
            for batch_idx, (cln_img, targets) in enumerate(cln_trainloader):
                str_ = f'Decoupling Benign Features, '
                str_ += f'epoch: {m:d}, loss: {tloss/(batch_idx+1):.4f}, loss_pos_pred: {tloss_pos_pred/(batch_idx+1):.4f}'
                str_ += f', loss_neg_pred: {tloss_neg_pred/(batch_idx+1):.4f}, mask_norm: {mask_norm:.4f}'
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
                loss = loss_pos_pred - loss_neg_pred
                
                loss.backward()
                opt_m.step()
                
                tloss += loss.item()
                tloss_pos_pred += loss_pos_pred.item()
                tloss_neg_pred += loss_neg_pred.item()
        print()
                
        feat_mask = m_gen.get_raw_mask().detach()
        max_bd_feat = -float('inf')
        
        # bd_gen = UNet(n_channels=3, num_classes=3, base_filter_num=32, num_blocks=4)
        bd_gen = UNet(n_channels=self.num_channels, num_classes=num_classes_local, base_filter_num=self.configuration['base_filter_num'], num_blocks=4)
        if self.num_channels == 1:
            bd_gen = UNet_MNIST(out_channel=num_classes_local, in_channels=self.num_channels)
        bd_gen.load_state_dict(self.generator.state_dict())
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
            for batch_idx, (cln_img, targets) in enumerate(cln_trainloader):
                str_ = f'Training Backdoor Generator, '
                str_ += f'epoch: {u:d}, loss: {tloss/(batch_idx+1):.4f}, loss_benign_feat: {tloss_benign_feat/(batch_idx+1):.4f}'
                str_ += f', loss_backdoor_feat: {tloss_backdoor_feat/(batch_idx+1):.4f}, loss_norm: {tloss_norm/(batch_idx+1):.4f}'
                print(f'\r{str_}', end='')
                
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
                
            if use_max_bd_feat and tloss_backdoor_feat > max_bd_feat:
                max_bd_feat = tloss_backdoor_feat
                final_bd_gen = deepcopy(bd_gen)
        print()
        
        if use_max_bd_feat and not max_bd_feat is None:
            bd_gen = final_bd_gen
            
        detected_tlabel = self.get_target_label(testloader=cln_trainloader, testmodel=self.torch_model.model, midmodel=bd_gen)
        print(f"\nTarget Label is {detected_tlabel}")
        
        return detected_tlabel
    
    
    def defend_extra(self):
        
        num_classes_local = 3 # self.num_classes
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
        latent_classifier = Dependable_Feature_Activations(self.torch_model, layer_numbers=[-2], detach_output=False)
        
        # cln_trainloader = box.get_dataloader(train="clean", batch_size=self.batch_size, shuffle=True)
        cln_trainloader = torch.utils.data.DataLoader(self.torch_model.data.test, batch_size=self.batch_size, shuffle=False)
        
        mse = torch.nn.MSELoss()
        ce = torch.nn.CrossEntropyLoss()
        
        tmp_img = tmp_img = torch.ones([1, self.num_channels] + list(self.preferred_size), device=self.device)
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
        
        bd_gen = UNet(n_channels=self.num_channels, num_classes=num_classes_local, base_filter_num=32, num_blocks=4)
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

        detected_tlabel = self.get_target_label(testloader=cln_trainloader, testmodel=self.torch_model.model, midmodel=bd_gen)
        print(f"Target Label is {detected_tlabel}")
        
        return detected_tlabel
    
    
    